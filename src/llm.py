"""OpenAI-compatible LLM extraction and fit-scoring layer."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Sequence

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, Field, ValidationError

from src.config import AppConfig, EnvSettings
from src.models import JobPosting, RawJob

logger = logging.getLogger(__name__)

MAX_RETRIES_CAP = 2
TRUNCATION_SUFFIX = "\n\n[TRUNCATED]"
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

TRIAGE_SYSTEM_PROMPT = """You are a fast technical job triage classifier.
Decide whether this job posting matches the candidate's target roles and location preferences.

Return ONLY a valid JSON object (no markdown commentary) with these exact keys:
{
  "relevant": true | false,
  "triage_score": integer from 1 to 10,
  "reason": "short 1-sentence reason"
}"""

SYSTEM_PROMPT = """You are a precise technical job analyst.
Extract structured job information and score role fit based strictly on the provided job posting and candidate preferences.

Scoring rules:
- Score 1/10 if the posting is closed/404, an aggregate search results page, requires relocation or work authorization outside the candidate's allowed locations, requires a completed degree/PhD/seniority the candidate lacks, or is unrelated to the target roles.
- Score 8-10/10 only for genuine, active matches on role focus, seniority, and location eligibility.

Return ONLY a valid JSON object (no markdown commentary) with these exact keys:
{
  "location": "string (confirmed location or empty string)",
  "remote_policy": "remote" | "hybrid" | "onsite" | "unknown",
  "salary_range": "string or null (only if explicitly mentioned)",
  "fit_score": integer from 1 to 10,
  "match_reasons": ["concise bullet strings (max 4)"],
  "red_flags": ["concise bullet strings (max 4)"],
  "skills": ["key technical skills (max 10)"],
  "summary": "concise 1-2 sentence summary of the role"
}"""


class LLMConfigError(ValueError):
    """Raised when required LLM configuration values are missing."""


class LLMCallLimitError(RuntimeError):
    """Raised when MAX_LLM_CALLS_PER_RUN has been reached."""


class TriageDecision(BaseModel):
    """Structured output returned by Tier 1 (`TRIAGE_MODEL`) relevance check."""

    relevant: bool
    triage_score: int = Field(ge=1, le=10)
    reason: str = ""


@dataclass(slots=True)
class ExtractionResult:
    """Outcome of extracting and scoring a single RawJob."""

    canonical_url: str
    posting: JobPosting | None = None
    filtered_out_reason: str | None = None
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls_used: int = 0

    @property
    def ok(self) -> bool:
        return self.posting is not None and self.error is None and self.filtered_out_reason is None

    @property
    def rejected_by_triage(self) -> bool:
        return self.filtered_out_reason is not None


def truncate_description(text: str, max_chars: int) -> str:
    """Truncate job description text to at most `max_chars` characters."""
    if max_chars <= 0:
        return ""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= len(TRUNCATION_SUFFIX):
        return cleaned[:max_chars]
    cutoff = max_chars - len(TRUNCATION_SUFFIX)
    return cleaned[:cutoff].rstrip() + TRUNCATION_SUFFIX


def parse_json_payload(content: str) -> dict[str, Any]:
    """Parse JSON from an LLM response with markdown code-fence and brace fallback."""
    text = content.strip()
    if not text:
        raise ValueError("Empty LLM response content")

    candidates: list[str] = [text]

    for match in _CODE_FENCE_RE.finditer(text):
        fenced = match.group(1).strip()
        if fenced:
            candidates.append(fenced)

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1].strip())

    last_err: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_err = exc
            continue
        if isinstance(parsed, dict):
            return parsed
        last_err = ValueError(f"Expected JSON object, got {type(parsed).__name__}")

    raise ValueError(f"Failed to parse JSON object from LLM response: {last_err}")


def _format_feedback_block(feedback_examples: dict[str, list[dict[str, Any]]] | None) -> str:
    if not feedback_examples:
        return ""
    lines: list[str] = []
    positive = feedback_examples.get("positive") or []
    negative = feedback_examples.get("negative") or []
    if positive:
        lines.append("Previously Liked/Applied Roles (score similar roles higher):")
        for item in positive[:5]:
            loc = item.get("location") or "Unspecified"
            lines.append(f"- {item.get('title', '')} @ {item.get('company', '')} ({loc})")
    if negative:
        lines.append("Previously Hidden/Rejected Roles (score similar roles lower):")
        for item in negative[:5]:
            loc = item.get("location") or "Unspecified"
            lines.append(f"- {item.get('title', '')} @ {item.get('company', '')} ({loc})")
    return ("\n".join(lines) + "\n") if lines else ""


def build_user_prompt(
    job: RawJob,
    app_cfg: AppConfig,
    feedback_examples: dict[str, list[dict[str, Any]]] | None = None,
) -> str:
    """Build the user prompt for a single job using `config.yaml` preferences."""
    target_roles = ", ".join(app_cfg.target_roles) if app_cfg.target_roles else "Any software engineering role"
    preferred_locations = (
        ", ".join(app_cfg.filters.locations) if app_cfg.filters.locations else "Any"
    )
    profile_line = (
        f"Candidate Profile & Constraints: {app_cfg.candidate_profile.strip()}\n"
        if app_cfg.candidate_profile.strip()
        else ""
    )
    feedback_block = _format_feedback_block(feedback_examples)
    truncated_desc = truncate_description(job.description_text, app_cfg.limits.max_input_chars)

    return (
        f"Candidate Target Roles: {target_roles}\n"
        f"Preferred Locations: {preferred_locations}\n"
        f"{profile_line}"
        f"{feedback_block}\n"
        f"Company: {job.company}\n"
        f"Title: {job.title}\n"
        f"Listed Location: {job.location or 'Unspecified'}\n"
        f"Source: {job.source}\n\n"
        f"Job Description:\n{truncated_desc or '(No description provided)'}"
    )


def _is_retryable_exception(exc: Exception) -> bool:
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError, TimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code >= 500 or exc.status_code == 429
    return False


def _extract_usage_tokens(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    return prompt_tokens, completion_tokens


def _extract_message_content(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        raise ValueError("LLM response contained no choices")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str):
        raise ValueError("LLM response message content is missing or non-string")
    return content


def _build_openai_client(api_key: str, base_url: str, timeout: float) -> OpenAI:
    kwargs: dict[str, Any] = {
        "api_key": api_key,
        "timeout": timeout,
        # Retries are handled explicitly below so total attempts stay strictly <= 1 + max_retries.
        "max_retries": 0,
    }
    if base_url.strip():
        kwargs["base_url"] = base_url.strip()
    return OpenAI(**kwargs)


class LLMClient:
    """OpenAI-compatible client enforcing strict caps, truncation, and Pydantic validation."""

    def __init__(
        self,
        env: EnvSettings,
        app_cfg: AppConfig,
        *,
        client: Any | None = None,
        triage_client: Any | None = None,
        model: str | None = None,
        max_retries: int = MAX_RETRIES_CAP,
        feedback_examples: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        self.env = env
        self.app_cfg = app_cfg
        self.feedback_examples = feedback_examples
        self.triage_model = env.triage_model.strip()
        self.two_tier_enabled = bool(self.triage_model)
        ranker_default = env.ranker_model.strip() or env.llm_model.strip()
        self.model = (model if model is not None else ranker_default).strip()
        self.max_retries = max(0, min(max_retries, MAX_RETRIES_CAP))
        self.max_calls = env.max_llm_calls_per_run
        self.calls_made = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

        if not self.model:
            raise LLMConfigError("LLM_MODEL (or RANKER_MODEL) must be set in .env or passed explicitly.")

        if client is not None:
            self._client = client
            self._triage_client = triage_client if triage_client is not None else client
        else:
            if not env.llm_api_key.strip():
                raise LLMConfigError("LLM_API_KEY must be set in .env.")
            self._client = _build_openai_client(
                env.llm_api_key,
                env.llm_base_url,
                env.request_timeout_seconds,
            )
            if triage_client is not None:
                self._triage_client = triage_client
            elif self.two_tier_enabled and (
                env.triage_base_url.strip() or env.triage_api_key.strip()
            ):
                t_key = env.triage_api_key.strip() or env.llm_api_key
                t_url = env.triage_base_url.strip() or env.llm_base_url
                self._triage_client = _build_openai_client(
                    t_key,
                    t_url,
                    env.request_timeout_seconds,
                )
            else:
                self._triage_client = self._client

    @property
    def remaining_calls(self) -> int:
        return max(0, self.max_calls - self.calls_made)

    def _request_completion(
        self,
        client: Any,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> Any:
        if self.calls_made >= self.max_calls:
            raise LLMCallLimitError(
                f"Reached MAX_LLM_CALLS_PER_RUN ({self.max_calls}); skipping remaining jobs."
            )
        self.calls_made += 1
        return client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )

    def _call_json_step(
        self,
        *,
        client: Any,
        model: str,
        system_prompt: str,
        user_prompt: str,
        job_url: str,
    ) -> tuple[dict[str, Any] | None, str | None, int, int, int]:
        prompt_tokens = 0
        completion_tokens = 0
        calls_used = 0
        last_error: str | None = None

        max_attempts = 1 + self.max_retries
        for attempt in range(1, max_attempts + 1):
            if self.calls_made >= self.max_calls:
                limit_msg = (
                    f"Reached MAX_LLM_CALLS_PER_RUN ({self.max_calls}); "
                    f"skipped {job_url}"
                )
                logger.warning(limit_msg)
                return None, last_error or limit_msg, prompt_tokens, completion_tokens, calls_used

            try:
                response = self._request_completion(client, model, system_prompt, user_prompt)
                calls_used += 1
            except LLMCallLimitError as exc:
                logger.warning("%s", exc)
                return None, str(exc), prompt_tokens, completion_tokens, calls_used
            except Exception as exc:
                calls_used += 1
                last_error = f"{type(exc).__name__}: {exc}"
                if _is_retryable_exception(exc) and attempt < max_attempts:
                    logger.warning(
                        "Retryable LLM error for %s (attempt %d/%d): %s",
                        job_url,
                        attempt,
                        max_attempts,
                        last_error,
                    )
                    continue
                logger.error("LLM call failed for %s: %s", job_url, last_error)
                return None, last_error, prompt_tokens, completion_tokens, calls_used

            p_tok, c_tok = _extract_usage_tokens(response)
            prompt_tokens += p_tok
            completion_tokens += c_tok
            self.total_prompt_tokens += p_tok
            self.total_completion_tokens += c_tok

            try:
                content = _extract_message_content(response)
                payload = parse_json_payload(content)
                return payload, None, prompt_tokens, completion_tokens, calls_used
            except ValueError as exc:
                err_msg = f"Malformed LLM output: {exc}"
                logger.warning("Skipping malformed LLM output for %s: %s", job_url, exc)
                return None, err_msg, prompt_tokens, completion_tokens, calls_used

        return None, last_error or "Unknown LLM extraction error", prompt_tokens, completion_tokens, calls_used

    def extract_job(self, job: RawJob) -> ExtractionResult:
        """Extract and validate a single `JobPosting` (with optional Tier 1 triage)."""
        prompt = build_user_prompt(job, self.app_cfg, feedback_examples=self.feedback_examples)
        total_p = 0
        total_c = 0
        total_calls = 0

        if self.two_tier_enabled:
            payload, err, p_tok, c_tok, calls = self._call_json_step(
                client=self._triage_client,
                model=self.triage_model,
                system_prompt=TRIAGE_SYSTEM_PROMPT,
                user_prompt=prompt,
                job_url=job.canonical_url,
            )
            total_p += p_tok
            total_c += c_tok
            total_calls += calls
            if err is not None or payload is None:
                return ExtractionResult(
                    canonical_url=job.canonical_url,
                    error=err,
                    prompt_tokens=total_p,
                    completion_tokens=total_c,
                    calls_used=total_calls,
                )

            try:
                decision = TriageDecision.model_validate(payload)
            except ValidationError as exc:
                err_msg = f"Malformed LLM output: {exc}"
                logger.warning("Skipping malformed triage output for %s: %s", job.canonical_url, exc)
                return ExtractionResult(
                    canonical_url=job.canonical_url,
                    error=err_msg,
                    prompt_tokens=total_p,
                    completion_tokens=total_c,
                    calls_used=total_calls,
                )

            min_score = self.app_cfg.limits.triage_min_score
            if not decision.relevant or decision.triage_score < min_score:
                reason = (
                    f"llm_triage_rejected:relevant={decision.relevant},"
                    f"score={decision.triage_score} ({decision.reason})"
                )
                logger.info("Triage filtered out %s: %s", job.canonical_url, reason)
                return ExtractionResult(
                    canonical_url=job.canonical_url,
                    filtered_out_reason=reason,
                    prompt_tokens=total_p,
                    completion_tokens=total_c,
                    calls_used=total_calls,
                )

        payload, err, p_tok, c_tok, calls = self._call_json_step(
            client=self._client,
            model=self.model,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            job_url=job.canonical_url,
        )
        total_p += p_tok
        total_c += c_tok
        total_calls += calls
        if err is not None or payload is None:
            return ExtractionResult(
                canonical_url=job.canonical_url,
                error=err,
                prompt_tokens=total_p,
                completion_tokens=total_c,
                calls_used=total_calls,
            )

        try:
            posting = self._build_job_posting(job, payload)
        except ValidationError as exc:
            err_msg = f"Malformed LLM output: {exc}"
            logger.warning("Skipping malformed LLM output for %s: %s", job.canonical_url, exc)
            return ExtractionResult(
                canonical_url=job.canonical_url,
                error=err_msg,
                prompt_tokens=total_p,
                completion_tokens=total_c,
                calls_used=total_calls,
            )

        return ExtractionResult(
            canonical_url=job.canonical_url,
            posting=posting,
            prompt_tokens=total_p,
            completion_tokens=total_c,
            calls_used=total_calls,
        )

    def extract_batch(self, jobs: Sequence[RawJob]) -> list[ExtractionResult]:
        """Extract a sequence of jobs, halting cleanly when `MAX_LLM_CALLS_PER_RUN` is hit."""
        results: list[ExtractionResult] = []
        for job in jobs:
            if self.calls_made >= self.max_calls:
                logger.warning(
                    "Halting LLM batch: MAX_LLM_CALLS_PER_RUN (%d) reached (%d/%d processed).",
                    self.max_calls,
                    len(results),
                    len(jobs),
                )
                break
            results.append(self.extract_job(job))
        return results

    @staticmethod
    def _build_job_posting(job: RawJob, payload: dict[str, Any]) -> JobPosting:
        merged = dict(payload)
        merged["canonical_url"] = job.canonical_url
        merged["company"] = job.company
        merged["title"] = job.title
        if job.location.strip():
            merged["location"] = job.location
        elif not isinstance(merged.get("location"), str):
            merged["location"] = ""
        return JobPosting.model_validate(merged)
