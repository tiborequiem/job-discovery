"""Custom form-question mapper grounded strictly in CandidateProfile and AnswersBank."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal, Sequence

from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from src.apply.profile import AnswersBank, CandidateProfile
from src.config import EnvSettings
from src.llm import parse_json_payload

logger = logging.getLogger(__name__)

MAPPER_SYSTEM_PROMPT = """You are a strict job application form-field mapper.
You will receive a candidate's verified profile facts, an approved answers bank, and a list of unmatched form fields.

STRICT RULES:
1. Map ONLY from the provided candidate profile and answers bank.
2. NEVER invent facts, metrics, employers, dates, or write generic essays/cover letters.
3. For any field whose answer is not explicitly supported by the profile or answers bank, or any novel/open-ended question, return action "NEEDS_HUMAN".
4. If a field provides `options`, any "FILL" `value` MUST exactly match one of the provided options.

Return ONLY a valid JSON object with this exact shape:
{
  "mappings": {
    "<field_id>": {
      "action": "FILL" | "NEEDS_HUMAN",
      "value": "string or null",
      "reason": "short explanation"
    }
  }
}"""


class FormField(BaseModel):
    """Extracted form field metadata from an ATS application page."""

    field_id: str
    label: str
    input_type: str = "text"
    required: bool = False
    options: list[str] = Field(default_factory=list)


class FieldMappingResult(BaseModel):
    """Resolved mapping decision for a single form field."""

    field_id: str
    label: str
    action: Literal["FILL", "NEEDS_HUMAN"]
    value: str | None = None
    source: Literal["profile", "answers_bank", "llm", "escalated"]
    reason: str = ""


class LLMFieldDecision(BaseModel):
    """Single field decision returned by the optional LLM mapper call."""

    action: Literal["FILL", "NEEDS_HUMAN"]
    value: str | None = None
    reason: str = ""


class LLMBatchMappingResponse(BaseModel):
    """Top-level Pydantic validation schema for LLM form mapping output."""

    mappings: dict[str, LLMFieldDecision] = Field(default_factory=dict)


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _match_option(candidate_value: str, options: Sequence[str]) -> str | None:
    if not options:
        return candidate_value
    norm_val = _normalize_text(candidate_value)
    for opt in options:
        if _normalize_text(opt) == norm_val:
            return opt
    if norm_val in {"yes", "true", "y"}:
        for opt in options:
            if _normalize_text(opt) in {"yes", "true"}:
                return opt
    if norm_val in {"no", "false", "n"}:
        for opt in options:
            if _normalize_text(opt) in {"no", "false"}:
                return opt
    return None


def match_field_deterministically(
    field: FormField,
    profile: CandidateProfile,
    bank: AnswersBank,
) -> FieldMappingResult | None:
    """Attempt deterministic keyword matching via AnswersBank then CandidateProfile."""
    haystack = _normalize_text(f"{field.label} {field.field_id}")

    for rule in bank.rules:
        if any(_normalize_text(pattern) in haystack for pattern in rule.patterns):
            matched_val = _match_option(rule.answer, field.options)
            if matched_val is not None:
                return FieldMappingResult(
                    field_id=field.field_id,
                    label=field.label,
                    action="FILL",
                    value=matched_val,
                    source="answers_bank",
                    reason=f"Matched answers_bank rule '{rule.id}'",
                )

    profile_aliases: list[tuple[tuple[str, ...], str]] = [
        (("linkedin",), profile.linkedin_url),
        (("github",), profile.github_url),
        (("portfolio", "personal website", "website"), profile.portfolio_url),
        (("university", "school", "college"), profile.university),
        (("degree", "major"), profile.degree),
        (
            ("graduation year", "expected graduation", "graduation date"),
            str(profile.graduation_year) if profile.graduation_year is not None else "",
        ),
        (("gpa",), str(profile.gpa) if profile.gpa is not None else ""),
        (("current location", "city", "location"), profile.location),
    ]

    for keywords, raw_val in profile_aliases:
        cleaned = raw_val.strip()
        if not cleaned:
            continue
        if any(kw in haystack for kw in keywords):
            matched_val = _match_option(cleaned, field.options)
            if matched_val is not None:
                return FieldMappingResult(
                    field_id=field.field_id,
                    label=field.label,
                    action="FILL",
                    value=matched_val,
                    source="profile",
                    reason=f"Matched profile attribute ({keywords[0]})",
                )

    return None


def _build_llm_mapper_prompt(
    fields: Sequence[FormField],
    profile: CandidateProfile,
    bank: AnswersBank,
) -> str:
    profile_payload = profile.model_dump(mode="json")
    bank_payload = bank.model_dump(mode="json")
    fields_payload = [f.model_dump(mode="json") for f in fields]
    return (
        f"Candidate Profile:\n{json.dumps(profile_payload, indent=2)}\n\n"
        f"Approved Answers Bank:\n{json.dumps(bank_payload, indent=2)}\n\n"
        f"Unmatched Form Fields:\n{json.dumps(fields_payload, indent=2)}"
    )


def _call_mapper_llm(
    fields: Sequence[FormField],
    profile: CandidateProfile,
    bank: AnswersBank,
    env: EnvSettings,
    *,
    client: Any | None = None,
) -> dict[str, FieldMappingResult]:
    if client is None:
        if not env.llm_api_key.strip() or not env.llm_model.strip():
            raise ValueError("LLM credentials not configured")
        client_kwargs: dict[str, Any] = {
            "api_key": env.llm_api_key,
            "timeout": env.request_timeout_seconds,
        }
        if env.llm_base_url.strip():
            client_kwargs["base_url"] = env.llm_base_url
        client = OpenAI(**client_kwargs)

    model = env.llm_model.strip() or "gpt-4o-mini"
    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": MAPPER_SYSTEM_PROMPT},
            {"role": "user", "content": _build_llm_mapper_prompt(fields, profile, bank)},
        ],
    )
    content = (response.choices[0].message.content or "").strip()
    payload = parse_json_payload(content)
    validated = LLMBatchMappingResponse.model_validate(payload)

    resolved: dict[str, FieldMappingResult] = {}
    for field in fields:
        decision = validated.mappings.get(field.field_id)
        if decision is None or decision.action != "FILL" or not (decision.value or "").strip():
            resolved[field.field_id] = FieldMappingResult(
                field_id=field.field_id,
                label=field.label,
                action="NEEDS_HUMAN",
                value=None,
                source="escalated",
                reason=(decision.reason if decision and decision.reason else "Uncertain or unsupported by profile"),
            )
            continue

        matched_val = _match_option(decision.value.strip(), field.options)
        if matched_val is None:
            resolved[field.field_id] = FieldMappingResult(
                field_id=field.field_id,
                label=field.label,
                action="NEEDS_HUMAN",
                value=None,
                source="escalated",
                reason="LLM value did not match available options",
            )
            continue

        resolved[field.field_id] = FieldMappingResult(
            field_id=field.field_id,
            label=field.label,
            action="FILL",
            value=matched_val,
            source="llm",
            reason=decision.reason or "Mapped from profile/answers bank via LLM",
        )
    return resolved


def map_fields(
    fields: Sequence[FormField],
    profile: CandidateProfile,
    bank: AnswersBank,
    *,
    env: EnvSettings | None = None,
    use_llm: bool = True,
    llm_client: Any | None = None,
) -> list[FieldMappingResult]:
    """Map form fields deterministically first, then optionally via one strict LLM call."""
    results_by_id: dict[str, FieldMappingResult] = {}
    unmatched: list[FormField] = []

    for field in fields:
        matched = match_field_deterministically(field, profile, bank)
        if matched is not None:
            results_by_id[field.field_id] = matched
        else:
            unmatched.append(field)

    if unmatched:
        can_call_llm = use_llm and (
            llm_client is not None
            or (env is not None and bool(env.llm_api_key.strip()) and bool(env.llm_model.strip()))
        )
        if can_call_llm:
            effective_env = env or EnvSettings(_env_file=None)
            try:
                llm_resolved = _call_mapper_llm(
                    unmatched,
                    profile,
                    bank,
                    effective_env,
                    client=llm_client,
                )
                results_by_id.update(llm_resolved)
            except (ValidationError, ValueError, Exception) as exc:
                logger.warning("LLM field mapping failed; escalating %d field(s): %s", len(unmatched), exc)
                for field in unmatched:
                    results_by_id[field.field_id] = FieldMappingResult(
                        field_id=field.field_id,
                        label=field.label,
                        action="NEEDS_HUMAN",
                        value=None,
                        source="escalated",
                        reason=f"LLM mapping fallback failed: {exc}",
                    )
        else:
            for field in unmatched:
                results_by_id[field.field_id] = FieldMappingResult(
                    field_id=field.field_id,
                    label=field.label,
                    action="NEEDS_HUMAN",
                    value=None,
                    source="escalated",
                    reason="No deterministic rule matched",
                )

    return [results_by_id[f.field_id] for f in fields]
