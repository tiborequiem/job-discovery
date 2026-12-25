"""Unit tests for URL normalization, SQLite deduplication, and run stats."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from src.db import Database, compute_dedup_hash, normalize_url
from src.models import JobPosting, RawJob, RunStats


def _make_job(
    url: str = "https://boards.greenhouse.io/acme/jobs/123",
    company: str = "acme",
    title: str = "Backend Engineer",
    location: str = "Remote",
) -> RawJob:
    return RawJob(
        canonical_url=normalize_url(url),
        dedup_hash=compute_dedup_hash(company, title, location),
        source="greenhouse",
        company=company,
        title=title,
        location=location,
        description_text="Build APIs in Python.",
        posted_at=datetime(2026, 12, 15, 10, 0, tzinfo=UTC),
        raw_id="123",
    )


def test_normalize_url_strips_tracking_and_trailing_slash() -> None:
    raw = "HTTPS://Boards.Greenhouse.io/acme/jobs/123/?gh_src=abc&utm_source=linkedin&gh_jid=999#apply"
    assert normalize_url(raw) == "https://boards.greenhouse.io/acme/jobs/123?gh_jid=999"


def test_normalize_url_collapses_wuzzuf_arabic_and_english_internship_mirrors() -> None:
    ar = "https://wuzzuf.net/ar/internship/abc123-ml-intern-cairo-egypt/?utm_source=searxng"
    en = "https://www.wuzzuf.net/internship/abc123-ml-intern-cairo-egypt/"
    assert normalize_url(ar) == "https://wuzzuf.net/internship/abc123-ml-intern-cairo-egypt"
    assert normalize_url(en) == normalize_url(ar)


def test_database_dedup_by_url_and_secondary_hash(tmp_path: Path) -> None:
    db_file = tmp_path / "jobs.db"
    job1 = _make_job("https://boards.greenhouse.io/acme/jobs/123?utm_source=x")
    job2_same_url = _make_job("https://boards.greenhouse.io/acme/jobs/123/?gh_src=y")
    job3_same_role_diff_url = _make_job(
        url="https://acme.com/careers/backend-engineer",
        company=" Acme ",
        title="Backend   Engineer",
        location="remote",
    )

    with Database(db_file) as db:
        assert db.record_job(job1, status="discovered") is True
        assert db.is_seen(job2_same_url.canonical_url) is True
        assert db.record_job(job2_same_url) is False
        assert db.is_seen(job3_same_role_diff_url.canonical_url, job3_same_role_diff_url.dedup_hash) is True
        assert db.record_job(job3_same_role_diff_url) is False


def test_database_status_updates_and_run_stats(tmp_path: Path) -> None:
    db_file = tmp_path / "jobs.db"
    job = _make_job()
    posting = JobPosting(
        canonical_url=job.canonical_url,
        company="acme",
        title="Backend Engineer",
        location="Remote",
        remote_policy="remote",
        fit_score=9,
        match_reasons=["Python", "APIs"],
        skills=["Python", "SQLite"],
        summary="Strong backend role.",
    )

    with Database(db_file) as db:
        run_id = db.start_run()
        assert db.record_job(job, status="discovered") is True
        db.mark_status(job.canonical_url, "extracted", posting=posting)
        db.finish_run(
            RunStats(
                run_id=run_id,
                discovered_count=1,
                extracted_count=1,
                prompt_tokens=150,
                completion_tokens=45,
            )
        )

        stats = db.get_stats()
        assert stats["total_jobs"] == 1
        assert stats["by_status"] == {"extracted": 1}
        assert stats["total_runs"] == 1
        assert stats["total_prompt_tokens"] == 150
        assert stats["total_completion_tokens"] == 45


def test_database_migrates_user_status_and_queries_jobs(tmp_path: Path) -> None:
    import sqlite3

    db_file = tmp_path / "legacy.db"
    # Create legacy table without user_status column to verify safe migration.
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        """
        CREATE TABLE seen_jobs (
            canonical_url TEXT PRIMARY KEY,
            dedup_hash TEXT NOT NULL,
            source TEXT NOT NULL,
            company TEXT NOT NULL,
            title TEXT NOT NULL,
            location TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            retry_count INTEGER NOT NULL DEFAULT 0,
            error TEXT,
            posted_at TEXT,
            first_seen_at TEXT NOT NULL,
            first_seen_date TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            raw_description TEXT,
            extracted_json TEXT
        )
        """
    )
    conn.commit()
    conn.close()

    job1 = _make_job("https://boards.greenhouse.io/acme/jobs/1", "acme", "Backend Intern", "Cairo")
    job2 = _make_job("https://t.me/cs/2", "cs", "ML Intern", "Remote")

    p1 = JobPosting(
        canonical_url=job1.canonical_url,
        company="acme",
        title="Backend Intern",
        location="Cairo",
        remote_policy="hybrid",
        fit_score=9,
        skills=["Python", "SQL"],
        summary="Backend internship in Cairo.",
    )
    p2 = JobPosting(
        canonical_url=job2.canonical_url,
        company="cs",
        title="ML Intern",
        location="Remote",
        remote_policy="remote",
        fit_score=6,
        skills=["PyTorch"],
        summary="Remote ML internship.",
    )

    with Database(db_file) as db:
        db.record_job(job1, status="discovered")
        db.mark_status(job1.canonical_url, "extracted", posting=p1)
        db.record_job(job2, status="discovered")
        db.mark_status(job2.canonical_url, "extracted", posting=p2)

        assert db.set_user_status(job2.canonical_url, "hidden") is True
        assert db.set_user_status("https://unknown.example.com/1", "saved") is False

        active = db.query_extracted_jobs(user_status="active")
        assert [j["title"] for j in active["jobs"]] == ["Backend Intern"]
        assert active["jobs"][0]["raw_description"] == "Build APIs in Python."
        assert active["jobs"][0]["applied_at"] is None
        assert active["jobs"][0]["application_stage"] == "applied"
        assert active["jobs"][0]["notes"] == ""
        assert active["counts"] == {"active": 1, "inbox": 1, "saved": 0, "applied": 0, "hidden": 1}
        assert db.conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        assert db.conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"

        assert db.set_user_status(job1.canonical_url, "applied") is True
        meta = db.set_job_meta(
            job1.canonical_url,
            application_stage="interview",
            notes="Phone screen scheduled for Monday",
        )
        assert meta is not None
        assert meta["application_stage"] == "interview"
        assert meta["notes"] == "Phone screen scheduled for Monday"
        assert meta["applied_at"] is not None

        applied = db.query_extracted_jobs(user_status="applied", search="Monday")
        assert len(applied["jobs"]) == 1
        assert applied["jobs"][0]["application_stage"] == "interview"
        assert applied["jobs"][0]["notes"] == "Phone screen scheduled for Monday"
        assert applied["jobs"][0]["applied_at"] == meta["applied_at"]

        assert db.set_job_meta("https://unknown.example.com/1", notes="x") is None

        hidden = db.query_extracted_jobs(user_status="hidden", search="PyTorch")
        assert [j["title"] for j in hidden["jobs"]] == ["ML Intern"]


def test_database_current_run_filtering(tmp_path: Path) -> None:
    db_file = tmp_path / "runs.db"
    job1 = _make_job("https://boards.greenhouse.io/acme/jobs/1", "acme", "Older Run Intern", "Cairo")
    job2 = _make_job("https://boards.greenhouse.io/acme/jobs/2", "beta", "Current Run Intern", "Cairo")

    p1 = JobPosting(
        canonical_url=job1.canonical_url,
        company="acme",
        title="Older Run Intern",
        location="Cairo",
        remote_policy="onsite",
        fit_score=8,
        summary="From run 1.",
    )
    p2 = JobPosting(
        canonical_url=job2.canonical_url,
        company="beta",
        title="Current Run Intern",
        location="Cairo",
        remote_policy="remote",
        fit_score=9,
        summary="From run 2.",
    )

    with Database(db_file) as db:
        run1 = db.start_run()
        db.record_job(job1, status="discovered")
        db.mark_status(job1.canonical_url, "extracted", posting=p1)
        db.finish_run(RunStats(run_id=run1, discovered_count=1, extracted_count=1))

        run2 = db.start_run()
        db.record_job(job2, status="discovered")
        db.mark_status(job2.canonical_url, "extracted", posting=p2)
        db.finish_run(RunStats(run_id=run2, discovered_count=1, extracted_count=1))

        latest = db.get_latest_run()
        assert latest is not None
        assert latest["id"] == run2

        run_postings = db.get_extracted_postings_for_run(latest)
        assert [p.title for p in run_postings] == ["Current Run Intern"]

        current_res = db.query_extracted_jobs(user_status="current_run")
        assert current_res["current_run"]["count"] == 1
        assert [j["title"] for j in current_res["jobs"]] == ["Current Run Intern"]
        assert current_res["jobs"][0]["is_current_run"] is True

        active_res = db.query_extracted_jobs(user_status="active")
        flags = {j["title"]: j["is_current_run"] for j in active_res["jobs"]}
        assert flags == {"Older Run Intern": False, "Current Run Intern": True}


def test_database_feedback_examples_and_source_quality_stats(tmp_path: Path) -> None:
    db_file = tmp_path / "quality.db"
    good = _make_job("https://wuzzuf.net/internship/1-ai-intern", "Exab", "AI Intern", "Cairo").model_copy(
        update={"source": "searxng"}
    )
    bad = _make_job("https://jobs.ashbyhq.com/foo/2", "foo", "Copy Intern", "Remote").model_copy(
        update={"source": "searxng"}
    )
    tg = _make_job("https://t.me/cs_internships/3", "lamdax", "SWE Intern", "Remote").model_copy(
        update={"source": "telegram"}
    )

    with Database(db_file) as db:
        for job, score in ((good, 9), (bad, 1), (tg, 8)):
            db.record_job(job, status="discovered")
            db.mark_status(
                job.canonical_url,
                "extracted",
                posting=JobPosting(
                    canonical_url=job.canonical_url,
                    company=job.company,
                    title=job.title,
                    location=job.location,
                    remote_policy="remote",
                    fit_score=score,
                    summary="Summary.",
                ),
            )
        db.set_user_status(good.canonical_url, "saved")
        db.set_user_status(bad.canonical_url, "hidden")

        feedback = db.get_feedback_examples(limit=5)
        assert [i["title"] for i in feedback["positive"]] == ["AI Intern"]
        assert [i["title"] for i in feedback["negative"]] == ["Copy Intern"]

        quality = db.get_source_quality_stats()
        assert quality["by_source"]["searxng"] == {
            "extracted": 2,
            "high": 1,
            "low": 1,
            "hit_rate_pct": 50.0,
        }
        assert quality["by_source"]["telegram"]["hit_rate_pct"] == 100.0
        assert quality["noisy_searxng_domains"][0]["domain"] == "jobs.ashbyhq.com"
        assert quality["noisy_searxng_domains"][0]["low"] == 1
