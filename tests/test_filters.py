"""Unit tests for deterministic pre-filtering."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from src.config import FilterConfig
from src.db import compute_dedup_hash, normalize_url
from src.filters import passes_prefilter
from src.models import RawJob


def _job(title: str = "Senior Backend Engineer", location: str = "Remote - Europe", age_days: int = 2) -> RawJob:
    posted_at = datetime(2026, 12, 16, 12, 0, tzinfo=UTC) - timedelta(days=age_days)
    return RawJob(
        canonical_url=normalize_url("https://example.com/jobs/1"),
        dedup_hash=compute_dedup_hash("acme", title, location),
        source="greenhouse",
        company="acme",
        title=title,
        location=location,
        posted_at=posted_at,
    )


def test_prefilter_accepts_matching_job() -> None:
    cfg = FilterConfig(
        include_title_keywords=["backend"],
        exclude_title_keywords=["intern"],
        locations=["remote"],
        max_age_days=14,
    )
    now = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
    passed, reason = passes_prefilter(_job(), cfg, now=now)
    assert passed is True
    assert reason is None


def test_prefilter_rejects_excluded_title() -> None:
    cfg = FilterConfig(include_title_keywords=["backend"], exclude_title_keywords=["intern"])
    passed, reason = passes_prefilter(_job(title="Backend Engineering Intern"), cfg)
    assert passed is False
    assert reason == "excluded_title_keyword:intern"


def test_prefilter_rejects_location_mismatch() -> None:
    cfg = FilterConfig(include_title_keywords=["backend"], locations=["berlin"], allow_empty_location=False)
    passed, reason = passes_prefilter(_job(location="San Francisco, US"), cfg)
    assert passed is False
    assert reason == "location_mismatch:San Francisco, US"


def test_prefilter_rejects_stale_job() -> None:
    cfg = FilterConfig(include_title_keywords=["backend"], max_age_days=7)
    now = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
    passed, reason = passes_prefilter(_job(age_days=20), cfg, now=now)
    assert passed is False
    assert reason == "older_than_7_days"
