"""Unit tests for deterministic pre-filtering and post-scrape checks."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from src.config import FilterConfig
from src.db import compute_dedup_hash, normalize_url
from src.filters import matches_keyword, passes_post_scrape_filter, passes_prefilter
from src.models import RawJob


def _job(
    title: str = "Senior Backend Engineer",
    location: str = "Remote - Europe",
    age_days: int = 2,
    *,
    source: str = "greenhouse",
    description_text: str = "",
) -> RawJob:
    posted_at = datetime(2026, 12, 16, 12, 0, tzinfo=UTC) - timedelta(days=age_days)
    return RawJob(
        canonical_url=normalize_url("https://example.com/jobs/1"),
        dedup_hash=compute_dedup_hash("acme", title, location),
        source=source,  # type: ignore[arg-type]
        company="acme",
        title=title,
        location=location,
        description_text=description_text,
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


def test_matches_keyword_uses_word_boundaries_for_ascii() -> None:
    assert matches_keyword("System Design Intern", "design") is True
    assert matches_keyword("Engineering Lead", "lead") is True
    assert matches_keyword("Leaderboard Intern", "lead") is False
    assert matches_keyword("VP Engineering", "vp") is True
    assert matches_keyword("MVP Builder", "vp") is False
    assert matches_keyword("C++ Backend Intern", "c++") is True
    assert matches_keyword(".NET Developer Intern", ".net") is True
    assert matches_keyword("فرصة تدريب في القاهرة", "تدريب") is True


def test_prefilter_two_part_role_gate() -> None:
    cfg = FilterConfig(
        include_title_keywords=["intern", "internship"],
        required_role_keywords=["backend", "software", "ml", "ai"],
    )
    assert passes_prefilter(_job(title="Copy Editing Intern", location=""), cfg) == (
        False,
        "missing_required_role_keyword",
    )
    assert passes_prefilter(_job(title="Backend Engineering Intern", location=""), cfg) == (
        True,
        None,
    )
    # Generic program title falls back to snippet/description when available.
    assert passes_prefilter(
        _job(
            title="Summer 2027 Internship Program",
            location="",
            description_text="Join our backend and AI engineering team.",
        ),
        cfg,
    ) == (True, None)


def test_prefilter_rejects_foreign_remote_regions_but_keeps_egypt_and_global() -> None:
    cfg = FilterConfig(
        include_title_keywords=["intern"],
        locations=["remote", "egypt", "emea", "global"],
        reject_remote_region_hints=["us", "uk", "india", "eu"],
    )
    assert passes_prefilter(_job(title="Backend Intern", location="Remote - US"), cfg) == (
        False,
        "foreign_remote_region:us",
    )
    assert passes_prefilter(_job(title="Backend Intern", location="Remote (EMEA - EU only)"), cfg) == (
        False,
        "foreign_remote_region:eu",
    )
    assert passes_prefilter(_job(title="Backend Intern", location="Remote; Egypt"), cfg) == (True, None)
    assert passes_prefilter(_job(title="Backend Intern", location="Remote - Global"), cfg) == (True, None)
    assert passes_prefilter(_job(title="Backend Intern", location="Remote - EMEA"), cfg) == (True, None)


def test_prefilter_allows_telegram_full_text_match() -> None:
    cfg = FilterConfig(
        include_title_keywords=["intern", "internship", "تدريب"],
        required_role_keywords=["backend", "python", "ai"],
        allow_empty_location=True,
    )
    job = _job(
        title="We are hiring at Acme!",
        location="",
        source="telegram",
        description_text="Line 1\nLine 2\nSummer internship in Python backend engineering.",
    )
    assert passes_prefilter(job, cfg) == (True, None)


def test_post_scrape_filter_rejects_dead_short_and_ineligible_pages() -> None:
    cfg = FilterConfig(exclude_content_patterns=["convention de stage", "requires us citizenship"])

    dead_job = _job(
        title="Backend Intern",
        source="searxng",
        description_text="Error 404 Page Not Found. Sorry, the link you followed may be broken or removed. " * 2,
    )
    assert passes_post_scrape_filter(dead_job, cfg) == (
        False,
        "excluded_content:404 page not found",
    )

    short_job = _job(title="Backend Intern", source="searxng", description_text="Sign in to apply.")
    assert passes_post_scrape_filter(short_job, cfg) == (False, "scraped_content_too_short")

    france_job = _job(
        title="Backend Intern",
        source="searxng",
        description_text=(
            "Join our engineering team in Paris for a 6-month internship. "
            "Candidates must provide a Convention de Stage signed by their French university."
        ),
    )
    assert passes_post_scrape_filter(france_job, cfg) == (
        False,
        "excluded_content:convention de stage",
    )

    valid_job = _job(
        title="Backend Intern",
        source="searxng",
        description_text=(
            "Join our Cairo engineering team to build scalable Python APIs, PostgreSQL services, "
            "and automated test suites during a 12-week paid internship."
        ),
    )
    assert passes_post_scrape_filter(valid_job, cfg) == (True, None)
