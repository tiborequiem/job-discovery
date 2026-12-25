"""Unit tests for the OpenAI-compatible LLM extraction layer (`src/llm.py`)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from openai import APITimeoutError, BadRequestError

from src.config import AppConfig, EnvSettings, FilterConfig, LimitsConfig
from src.db import compute_dedup_hash
from src.llm import (
    MAX_RETRIES_CAP,
    TRUNCATION_SUFFIX,
    LLMClient,
    LLMConfigError,
    parse_json_payload,
    truncate_description,
)
from src.models import RawJob


def _make_job(
    idx: int = 1,
    description_text: str = "Build distributed Python backend services and APIs.",
    location: str = "Remote - Europe",
) -> RawJob:
    company = "Acme"
    title = f"Backend Engineer {idx}"
    return RawJob(
        canonical_url=f"https://jobs.example.com/{idx}",
        dedup_hash=compute_dedup_hash(company, title, location),
        source="greenhouse",
        company=company,
        title=title,
        location=location,
        description_text=description_text,
    )


def _make_env(**overrides) -> EnvSettings:
    defaults = {
        "llm_base_url": "https://api.example.com/v1",
        "llm_api_key": "test-key",
        "llm_model": "gpt-4o-mini",
        "max_llm_calls_per_run": 50,
        "request_timeout_seconds": 15.0,
    }
    defaults.update(overrides)
    return EnvSettings(_env_file=None, **defaults)


def _make_app_cfg(max_input_chars: int = 8000) -> AppConfig:
    return AppConfig(
        target_roles=["Backend Engineer"],
        filters=FilterConfig(locations=["remote", "europe"]),
        limits=LimitsConfig(max_input_chars=max_input_chars),
    )


def _fake_response(content: str, prompt_tokens: int = 120, completion_tokens: int = 45) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def _valid_payload(**overrides) -> dict:
    data = {
        "location": "Remote",
        "remote_policy": "remote",
        "salary_range": "$140k-$170k",
        "fit_score": 8,
        "match_reasons": ["Strong Python backend fit", "Remote Europe"],
        "red_flags": [],
        "skills": ["Python", "SQL", "REST"],
        "summary": "Backend engineer building core APIs.",
    }
    data.update(overrides)
    return data


def test_truncate_description() -> None:
    short = "Short description."
    assert truncate_description(short, 500) == short

    long_text = "x" * 1000
    truncated = truncate_description(long_text, 600)
    assert len(truncated) <= 600
    assert truncated.endswith(TRUNCATION_SUFFIX)

    assert truncate_description("abc", 0) == ""
    assert truncate_description("abcdef", 4) == "abcd"


def test_parse_json_payload_variants() -> None:
    assert parse_json_payload('{"fit_score": 8}') == {"fit_score": 8}

    fenced = 'Here is the result:\n```json\n{"fit_score": 7, "summary": "Good"}\n```'
    assert parse_json_payload(fenced) == {"fit_score": 7, "summary": "Good"}

    plain_fence = '```\n{"fit_score": 6}\n```'
    assert parse_json_payload(plain_fence) == {"fit_score": 6}

    prose_wrapped = 'Analysis complete: {"fit_score": 9} -- done.'
    assert parse_json_payload(prose_wrapped) == {"fit_score": 9}

    with pytest.raises(ValueError):
        parse_json_payload("")

    with pytest.raises(ValueError):
        parse_json_payload('["not", "an", "object"]')

    with pytest.raises(ValueError):
        parse_json_payload("not json at all")


def test_build_user_prompt_includes_feedback_examples() -> None:
    from src.llm import build_user_prompt

    prompt = build_user_prompt(
        _make_job(),
        _make_app_cfg(),
        feedback_examples={
            "positive": [{"company": "Exab", "title": "AI Intern", "location": "Cairo"}],
            "negative": [{"company": "Acme", "title": "Copy Intern", "location": "US"}],
        },
    )
    assert "Previously Liked/Applied Roles" in prompt
    assert "AI Intern @ Exab (Cairo)" in prompt
    assert "Previously Hidden/Rejected Roles" in prompt
    assert "Copy Intern @ Acme (US)" in prompt


def test_llm_client_requires_config_and_caps_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(LLMConfigError):
        LLMClient(_make_env(llm_model=""), _make_app_cfg())

    with pytest.raises(LLMConfigError):
        LLMClient(_make_env(llm_api_key=""), _make_app_cfg())

    mock_openai_cls = MagicMock()
    monkeypatch.setattr("src.llm.OpenAI", mock_openai_cls)

    llm = LLMClient(_make_env(), _make_app_cfg(), max_retries=99)
    assert llm.max_retries == MAX_RETRIES_CAP
    mock_openai_cls.assert_called_once_with(
        api_key="test-key",
        timeout=15.0,
        max_retries=0,
        base_url="https://api.example.com/v1",
    )


def test_extract_job_success_and_truncation() -> None:
    mock_client = MagicMock()
    fenced_content = f"```json\n{json.dumps(_valid_payload())}\n```"
    mock_client.chat.completions.create.return_value = _fake_response(
        fenced_content, prompt_tokens=200, completion_tokens=60
    )

    llm = LLMClient(_make_env(), _make_app_cfg(max_input_chars=500), client=mock_client)
    oversized_job = _make_job(description_text="A" * 2000)

    result = llm.extract_job(oversized_job)
    assert result.ok
    assert result.posting is not None
    assert result.posting.canonical_url == oversized_job.canonical_url
    assert result.posting.company == "Acme"
    assert result.posting.fit_score == 8
    assert result.posting.remote_policy == "remote"
    assert result.prompt_tokens == 200
    assert result.completion_tokens == 60
    assert llm.calls_made == 1
    assert llm.total_prompt_tokens == 200
    assert llm.total_completion_tokens == 60

    sent_messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
    user_content = sent_messages[1]["content"]
    assert TRUNCATION_SUFFIX in user_content
    assert "A" * 600 not in user_content


def test_extract_job_malformed_output_skips_cleanly() -> None:
    mock_client = MagicMock()
    bad_payload = _valid_payload(fit_score=42)  # violates ge=1, le=10
    mock_client.chat.completions.create.return_value = _fake_response(json.dumps(bad_payload))

    llm = LLMClient(_make_env(), _make_app_cfg(), client=mock_client)
    result = llm.extract_job(_make_job())

    assert not result.ok
    assert result.posting is None
    assert result.error is not None
    assert "Malformed LLM output" in result.error
    assert mock_client.chat.completions.create.call_count == 1


def test_extract_job_retries_up_to_cap_then_succeeds() -> None:
    mock_client = MagicMock()
    dummy_req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    mock_client.chat.completions.create.side_effect = [
        APITimeoutError(request=dummy_req),
        APITimeoutError(request=dummy_req),
        _fake_response(json.dumps(_valid_payload())),
    ]

    llm = LLMClient(_make_env(), _make_app_cfg(), client=mock_client, max_retries=5)
    result = llm.extract_job(_make_job())

    assert result.ok
    assert result.calls_used == 3
    assert llm.calls_made == 3
    assert mock_client.chat.completions.create.call_count == 3


def test_extract_job_stops_after_max_retries_exhausted() -> None:
    mock_client = MagicMock()
    dummy_req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    mock_client.chat.completions.create.side_effect = APITimeoutError(request=dummy_req)

    llm = LLMClient(_make_env(), _make_app_cfg(), client=mock_client)
    result = llm.extract_job(_make_job())

    assert not result.ok
    assert result.calls_used == 3  # 1 initial + 2 retries
    assert "APITimeoutError" in (result.error or "")


def test_extract_job_does_not_retry_bad_request() -> None:
    mock_client = MagicMock()
    dummy_req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    dummy_resp = httpx.Response(400, request=dummy_req)
    mock_client.chat.completions.create.side_effect = BadRequestError(
        "Invalid request", response=dummy_resp, body=None
    )

    llm = LLMClient(_make_env(), _make_app_cfg(), client=mock_client)
    result = llm.extract_job(_make_job())

    assert not result.ok
    assert result.calls_used == 1
    assert mock_client.chat.completions.create.call_count == 1


def test_extract_batch_enforces_max_calls_and_isolates_failures() -> None:
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        _fake_response("not valid json"),
        _fake_response(json.dumps(_valid_payload(fit_score=9))),
        _fake_response(json.dumps(_valid_payload(fit_score=7))),
    ]

    llm = LLMClient(
        _make_env(max_llm_calls_per_run=2),
        _make_app_cfg(),
        client=mock_client,
    )
    jobs = [_make_job(1), _make_job(2), _make_job(3)]
    results = llm.extract_batch(jobs)

    # Cap is 2 calls, so only 2 jobs are processed; job 1 fails validation, job 2 succeeds.
    assert len(results) == 2
    assert not results[0].ok
    assert results[1].ok
    assert results[1].posting is not None
    assert results[1].posting.fit_score == 9
    assert llm.calls_made == 2
    assert llm.remaining_calls == 0
    assert mock_client.chat.completions.create.call_count == 2


def test_two_tier_triage_rejects_without_calling_ranker() -> None:
    triage_client = MagicMock()
    ranker_client = MagicMock()
    triage_client.chat.completions.create.return_value = _fake_response(
        json.dumps({"relevant": False, "triage_score": 2, "reason": "Frontend only"}),
        prompt_tokens=50,
        completion_tokens=15,
    )

    env = _make_env(triage_model="llama-3.1-8b-instant", ranker_model="gpt-4o")
    llm = LLMClient(
        env,
        _make_app_cfg(),
        client=ranker_client,
        triage_client=triage_client,
    )
    assert llm.two_tier_enabled is True
    assert llm.model == "gpt-4o"

    result = llm.extract_job(_make_job())
    assert not result.ok
    assert result.rejected_by_triage
    assert "llm_triage_rejected" in (result.filtered_out_reason or "")
    assert result.calls_used == 1
    assert result.prompt_tokens == 50
    assert result.completion_tokens == 15
    assert triage_client.chat.completions.create.call_count == 1
    assert triage_client.chat.completions.create.call_args.kwargs["model"] == "llama-3.1-8b-instant"
    ranker_client.chat.completions.create.assert_not_called()


def test_two_tier_triage_passes_to_ranker_and_sums_tokens() -> None:
    triage_client = MagicMock()
    ranker_client = MagicMock()
    triage_client.chat.completions.create.return_value = _fake_response(
        json.dumps({"relevant": True, "triage_score": 8, "reason": "Strong backend fit"}),
        prompt_tokens=60,
        completion_tokens=20,
    )
    ranker_client.chat.completions.create.return_value = _fake_response(
        json.dumps(_valid_payload(fit_score=9)),
        prompt_tokens=180,
        completion_tokens=55,
    )

    env = _make_env(triage_model="llama-3.1-8b-instant", ranker_model="gpt-4o")
    llm = LLMClient(
        env,
        _make_app_cfg(),
        client=ranker_client,
        triage_client=triage_client,
    )

    result = llm.extract_job(_make_job())
    assert result.ok
    assert not result.rejected_by_triage
    assert result.posting is not None
    assert result.posting.fit_score == 9
    assert result.calls_used == 2
    assert result.prompt_tokens == 240
    assert result.completion_tokens == 75
    assert llm.calls_made == 2
    assert ranker_client.chat.completions.create.call_args.kwargs["model"] == "gpt-4o"


def test_two_tier_uses_separate_triage_endpoint_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_calls: list[dict] = []

    def fake_openai(**kwargs):
        created_calls.append(kwargs)
        return MagicMock()

    monkeypatch.setattr("src.llm.OpenAI", fake_openai)

    env = _make_env(
        triage_model="free-triage",
        triage_base_url="https://free-proxy.example.com/v1",
        triage_api_key="free-key",
        ranker_model="gpt-4o",
    )
    LLMClient(env, _make_app_cfg())

    assert len(created_calls) == 2
    assert created_calls[0]["base_url"] == "https://api.example.com/v1"
    assert created_calls[0]["api_key"] == "test-key"
    assert created_calls[1]["base_url"] == "https://free-proxy.example.com/v1"
    assert created_calls[1]["api_key"] == "free-key"


def test_build_user_prompt_includes_candidate_profile() -> None:
    from src.llm import build_user_prompt

    cfg = AppConfig(
        target_roles=["Backend Engineer Intern", "ML Intern"],
        candidate_profile="Based in Cairo, third-year student.",
        filters=FilterConfig(locations=["cairo", "remote"]),
    )
    prompt = build_user_prompt(_make_job(), cfg)
    assert "Candidate Profile & Constraints: Based in Cairo, third-year student." in prompt
