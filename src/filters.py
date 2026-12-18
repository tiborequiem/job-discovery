"""Deterministic pre-filtering before scraping or LLM calls."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from src.config import FilterConfig
from src.models import RawJob


def passes_prefilter(
    job: RawJob,
    filters: FilterConfig,
    now: datetime | None = None,
) -> tuple[bool, str | None]:
    """Evaluate a job against title, location, and freshness filters.

    Returns `(True, None)` if the job passes, or `(False, reason)` if filtered out.
    """
    title_lower = job.title.lower()

    for kw in filters.exclude_title_keywords:
        if kw.lower() in title_lower:
            return False, f"excluded_title_keyword:{kw}"

    if filters.include_title_keywords:
        if not any(kw.lower() in title_lower for kw in filters.include_title_keywords):
            return False, "missing_include_title_keyword"

    if filters.locations:
        loc_lower = job.location.strip().lower()
        if not loc_lower:
            if not filters.allow_empty_location:
                return False, "empty_location"
        elif not any(loc.lower() in loc_lower for loc in filters.locations):
            return False, f"location_mismatch:{job.location}"

    if filters.max_age_days is not None and job.posted_at is not None:
        reference_now = now or datetime.now(UTC)
        posted = job.posted_at if job.posted_at.tzinfo else job.posted_at.replace(tzinfo=UTC)
        cutoff = reference_now - timedelta(days=filters.max_age_days)
        if posted < cutoff:
            return False, f"older_than_{filters.max_age_days}_days"

    return True, None
