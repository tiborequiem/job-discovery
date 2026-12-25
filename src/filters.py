"""Deterministic pre-filtering before scraping or LLM calls."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

from src.config import FilterConfig
from src.models import RawJob

DEFAULT_DEAD_PAGE_PATTERNS: tuple[str, ...] = (
    "404 page not found",
    "page not found",
    "job is no longer available",
    "job no longer available",
    "this position has been filled",
    "position is no longer open",
    "this job has expired",
    "no longer accepting applications",
)

_LOCAL_REMOTE_SAFE_TOKENS: tuple[str, ...] = (
    "egypt",
    "cairo",
    "giza",
    "global",
    "worldwide",
    "anywhere",
    "mena",
    "emea",
    "القاهرة",
    "مصر",
)

_GENERIC_PROGRAM_TITLE_RE = re.compile(
    r"\b(?:summer|winter|spring|fall|202\d)\s+internship(?:\s+program(?:me)?)?\b",
    re.IGNORECASE,
)


def matches_keyword(text: str, keyword: str) -> bool:
    """Match a keyword with boundary awareness for ASCII words and substring fallback otherwise."""
    kw = keyword.strip().lower()
    if not kw:
        return False
    haystack = text.lower()
    if not kw.isascii():
        return kw in haystack

    prefix = r"\b" if kw[0].isalnum() else ""
    suffix = r"\b" if kw[-1].isalnum() else ""
    return re.search(f"{prefix}{re.escape(kw)}{suffix}", haystack) is not None


def _has_foreign_only_remote(location_text: str, hints: list[str]) -> str | None:
    if not hints:
        return None
    lower = location_text.lower()
    if "remote" not in lower:
        return None
    # Keep postings that explicitly include Egypt / global / MENA / EMEA.
    if any(token in lower for token in _LOCAL_REMOTE_SAFE_TOKENS if token != "emea"):
        return None
    # If EMEA appears alongside explicit EU/UK-only restrictions, still flag it.
    if "emea" in lower and not any(
        restricted in lower for restricted in ("only", "eu ", "uk ", "eea")
    ):
        return None
    for hint in hints:
        if matches_keyword(lower, hint):
            return hint
    return None


def _matches_content_reject(text: str, patterns: list[str]) -> str | None:
    if not text.strip():
        return None
    lower = text.lower()
    for pattern in (*DEFAULT_DEAD_PAGE_PATTERNS, *patterns):
        cleaned = pattern.strip().lower()
        if cleaned and cleaned in lower:
            return pattern.strip()
    return None


def passes_prefilter(
    job: RawJob,
    filters: FilterConfig,
    now: datetime | None = None,
) -> tuple[bool, str | None]:
    """Evaluate a job against title, role, location, snippet, and freshness filters.

    Returns `(True, None)` if the job passes, or `(False, reason)` if filtered out.
    """
    title_text = job.title.strip()
    desc_text = job.description_text.strip()

    for kw in filters.exclude_title_keywords:
        if matches_keyword(title_text, kw):
            return False, f"excluded_title_keyword:{kw}"

    # Telegram posts often place "intern" / "تدريب" below the first 1-2 lines.
    include_haystack = (
        f"{title_text}\n{desc_text}" if job.source == "telegram" and desc_text else title_text
    )
    if filters.include_title_keywords:
        if not any(matches_keyword(include_haystack, kw) for kw in filters.include_title_keywords):
            return False, "missing_include_title_keyword"

    if filters.required_role_keywords:
        title_has_role = any(matches_keyword(title_text, kw) for kw in filters.required_role_keywords)
        if not title_has_role:
            allow_desc_fallback = bool(
                desc_text and (job.source == "telegram" or _GENERIC_PROGRAM_TITLE_RE.search(title_text))
            )
            desc_has_role = allow_desc_fallback and any(
                matches_keyword(desc_text, kw) for kw in filters.required_role_keywords
            )
            if not desc_has_role:
                return False, "missing_required_role_keyword"

    if filters.locations:
        loc_lower = job.location.strip().lower()
        if not loc_lower:
            if not filters.allow_empty_location:
                return False, "empty_location"
        elif not any(matches_keyword(loc_lower, loc) for loc in filters.locations):
            return False, f"location_mismatch:{job.location}"
        else:
            foreign_hint = _has_foreign_only_remote(loc_lower, filters.reject_remote_region_hints)
            if foreign_hint is not None:
                return False, f"foreign_remote_region:{foreign_hint}"

    if desc_text:
        content_reason = _matches_content_reject(desc_text, filters.exclude_content_patterns)
        if content_reason is not None:
            return False, f"excluded_content:{content_reason}"

    if filters.max_age_days is not None and job.posted_at is not None:
        reference_now = now or datetime.now(UTC)
        posted = job.posted_at if job.posted_at.tzinfo else job.posted_at.replace(tzinfo=UTC)
        cutoff = reference_now - timedelta(days=filters.max_age_days)
        if posted < cutoff:
            return False, f"older_than_{filters.max_age_days}_days"

    return True, None


def passes_post_scrape_filter(job: RawJob, filters: FilterConfig) -> tuple[bool, str | None]:
    """Run lightweight deterministic checks on scraped Markdown before calling the LLM."""
    text = job.description_text.strip()
    if not text:
        return False, "empty_scraped_content"

    # Very short scraped bodies are typically 404 stubs or login walls.
    if len(text) < 80:
        return False, "scraped_content_too_short"

    content_reason = _matches_content_reject(text, filters.exclude_content_patterns)
    if content_reason is not None:
        return False, f"excluded_content:{content_reason}"

    return True, None
