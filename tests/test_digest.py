"""Unit tests for the idempotent Markdown digest generator (`src/digest.py`)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from src.db import Database, compute_dedup_hash
from src.digest import write_daily_digest
from src.models import JobPosting, RawJob, RunStats


def _make_raw(url: str, company: str, title: str, location: str = "Remote") -> RawJob:
    return RawJob(
        canonical_url=url,
        dedup_hash=compute_dedup_hash(company, title, location),
        source="greenhouse",
        company=company,
        title=title,
        location=location,
        description_text="Python backend services.",
        posted_at=datetime(2026, 12, 16, 8, 0, tzinfo=UTC),
    )


def _make_posting(raw: RawJob, fit_score: int, salary: str | None = None) -> JobPosting:
    return JobPosting(
        canonical_url=raw.canonical_url,
        company=raw.company,
        title=raw.title,
        location=raw.location,
        remote_policy="remote",
        salary_range=salary,
        fit_score=fit_score,
        match_reasons=["Python backend match"],
        red_flags=["On-call rotation"] if fit_score < 7 else [],
        skills=["Python", "SQLite"],
        summary=f"{raw.title} role at {raw.company}.",
    )


def test_write_daily_digest_empty(tmp_path: Path) -> None:
    db_file = tmp_path / "jobs.db"
    out_dir = tmp_path / "output"

    with Database(db_file) as db:
        digest_path = write_daily_digest(db, out_dir, target_date="2026-12-16")

    assert digest_path == out_dir / "2026-12-16.md"
    content = digest_path.read_text(encoding="utf-8")
    assert "# Job Discovery Digest — 2026-12-16" in content
    assert "No extracted jobs for 2026-12-16." in content


def test_write_daily_digest_grouped_sorted_and_idempotent(tmp_path: Path) -> None:
    db_file = tmp_path / "jobs.db"
    out_dir = tmp_path / "output"
    today = datetime.now(UTC).date().isoformat()

    top_job = _make_raw("https://jobs.example.com/1", "Acme", "Staff Backend Engineer")
    other_job = _make_raw("https://jobs.example.com/2", "Beta", "Platform Engineer")
    filtered_job = _make_raw("https://jobs.example.com/3", "Gamma", "Backend Intern")
    failed_job = _make_raw("https://jobs.example.com/4", "Delta", "Systems Engineer")
    yesterday_job = _make_raw("https://jobs.example.com/5", "OldCo", "Software Engineer")

    with Database(db_file) as db:
        run_id = db.start_run()
        db.record_job(top_job, status="discovered")
        db.mark_status(top_job.canonical_url, "extracted", posting=_make_posting(top_job, 9, "$180k"))

        db.record_job(other_job, status="discovered")
        db.mark_status(other_job.canonical_url, "extracted", posting=_make_posting(other_job, 5))

        db.record_job(filtered_job, status="filtered_out", error="excluded_title_keyword:intern")
        db.record_job(failed_job, status="failed", error="APITimeoutError: timed out")

        # Insert a record from another date to confirm date isolation.
        db.record_job(yesterday_job, status="discovered")
        db.mark_status(yesterday_job.canonical_url, "extracted", posting=_make_posting(yesterday_job, 10))
        db.conn.execute(
            "UPDATE seen_jobs SET first_seen_date = ? WHERE canonical_url = ?",
            ("2020-01-01", yesterday_job.canonical_url),
        )
        db.conn.commit()

        db.finish_run(
            RunStats(
                run_id=run_id,
                discovered_count=4,
                filtered_out_count=1,
                extracted_count=2,
                failed_count=1,
                prompt_tokens=300,
                completion_tokens=90,
            )
        )

        first_path = write_daily_digest(db, out_dir, target_date=today)
        first_text = first_path.read_text(encoding="utf-8")

        second_path = write_daily_digest(db, out_dir, target_date=today)
        second_text = second_path.read_text(encoding="utf-8")

    assert first_path == second_path
    assert first_text == second_text

    assert "## Top Matches (Score 7–10)" in first_text
    assert "### [9/10] Staff Backend Engineer — Acme" in first_text
    assert "$180k" in first_text
    assert "## Other Evaluated Roles (Score 1–6)" in first_text
    assert "### [5/10] Platform Engineer — Beta" in first_text
    assert "## Failed Extractions" in first_text
    assert "https://jobs.example.com/4" in first_text
    assert "**Filtered out:** 1" in first_text
    assert "300 / 90" in first_text
    assert "OldCo" not in first_text


def test_write_daily_digest_highlights_only_current_run_new_jobs(tmp_path: Path) -> None:
    db_file = tmp_path / "jobs.db"
    out_dir = tmp_path / "output"
    today = datetime.now(UTC).date().isoformat()

    earlier_job = _make_raw("https://jobs.example.com/10", "EarlierCo", "Backend Intern")
    new_job = _make_raw("https://jobs.example.com/20", "LatestCo", "ML Intern")

    with Database(db_file) as db:
        run1 = db.start_run()
        db.record_job(earlier_job, status="discovered")
        db.mark_status(earlier_job.canonical_url, "extracted", posting=_make_posting(earlier_job, 8))
        db.finish_run(RunStats(run_id=run1, discovered_count=1, extracted_count=1))

        run2 = db.start_run()
        db.record_job(new_job, status="discovered")
        db.mark_status(new_job.canonical_url, "extracted", posting=_make_posting(new_job, 9))
        db.finish_run(RunStats(run_id=run2, discovered_count=1, extracted_count=1))

        digest_path = write_daily_digest(
            db,
            out_dir,
            target_date=today,
            failed_sources=["eightfold/Microsoft: 429 Too Many Requests"],
        )

    content = digest_path.read_text(encoding="utf-8")
    assert "## Failed Sources (Partial Run Warning)" in content
    assert "eightfold/Microsoft: 429 Too Many Requests" in content
    current_section, rest = content.split("## Top Matches (Score 7–10)", maxsplit=1)
    assert f"## Newly Discovered (Current Run #{run2})" in current_section
    assert "LatestCo" in current_section
    assert "EarlierCo" not in current_section
    assert "EarlierCo" in rest
    assert "LatestCo" in rest
