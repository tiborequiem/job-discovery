"""Smoke and end-to-end tests for CLI commands."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

from typer.testing import CliRunner

from src.cli import app
from src.db import Database, compute_dedup_hash
from src.llm import ExtractionResult
from src.models import JobPosting, RawJob

runner = CliRunner()


def _write_test_config(tmp_path: Path) -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "\n".join(
            [
                "target_roles:",
                '  - "Backend Engineer"',
                "filters:",
                "  include_title_keywords:",
                '    - "backend"',
                "  exclude_title_keywords:",
                '    - "intern"',
                "  locations:",
                '    - "remote"',
                "  allow_empty_location: true",
                "  max_age_days: 14",
                "ats_boards:",
                "  greenhouse:",
                '    - "acme"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return cfg


def _make_job(url: str, title: str, location: str = "Remote") -> RawJob:
    return RawJob(
        canonical_url=url,
        dedup_hash=compute_dedup_hash("acme", title, location),
        source="greenhouse",
        company="acme",
        title=title,
        location=location,
        description_text="Build Python APIs.",
        posted_at=datetime.now(UTC),
    )


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "run" in result.stdout
    assert "test-source" in result.stdout
    assert "stats" in result.stdout


def test_cli_stats_empty_db(tmp_path: Path, monkeypatch) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text("target_roles: []\n", encoding="utf-8")
    db_file = tmp_path / "jobs.db"
    monkeypatch.setenv("DB_PATH", str(db_file))

    result = runner.invoke(app, ["stats", "--config", str(cfg)])
    assert result.exit_code == 0
    assert "Total jobs tracked: 0" in result.stdout


def test_cli_run_dry_run_skips_llm_and_db_writes(tmp_path: Path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path)
    db_file = tmp_path / "jobs.db"
    out_dir = tmp_path / "output"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("OUTPUT_DIR", str(out_dir))

    jobs = [
        _make_job("https://boards.greenhouse.io/acme/jobs/1", "Backend Engineer"),
        _make_job("https://boards.greenhouse.io/acme/jobs/2", "Backend Intern"),
    ]
    monkeypatch.setattr("src.cli.fetch_all_ats", lambda *args, **kwargs: (jobs, []))

    llm_cls = MagicMock()
    monkeypatch.setattr("src.cli.LLMClient", llm_cls)

    result = runner.invoke(app, ["run", "--config", str(cfg), "--dry-run"])
    assert result.exit_code == 0
    assert "Discovered: 2" in result.stdout
    assert "Filtered out: 1" in result.stdout
    assert "Candidates kept: 1" in result.stdout
    assert "Extracted: 0" in result.stdout
    llm_cls.assert_not_called()
    assert not out_dir.exists()

    with Database(db_file) as db:
        summary = db.get_stats()
        assert summary["total_jobs"] == 0
        assert summary["total_runs"] == 0


def test_cli_run_end_to_end_and_idempotent_rerun(tmp_path: Path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path)
    db_file = tmp_path / "jobs.db"
    out_dir = tmp_path / "output"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test-key")

    jobs = [
        _make_job("https://boards.greenhouse.io/acme/jobs/1", "Backend Engineer"),
        _make_job("https://boards.greenhouse.io/acme/jobs/2", "Backend Intern"),
        _make_job("https://boards.greenhouse.io/acme/jobs/3", "Senior Backend Engineer"),
    ]
    monkeypatch.setattr("src.cli.fetch_all_ats", lambda *args, **kwargs: (jobs, []))

    class FakeLLMClient:
        def __init__(self, env, app_cfg) -> None:
            self.env = env
            self.app_cfg = app_cfg

        def extract_batch(self, pending_jobs: list[RawJob]) -> list[ExtractionResult]:
            results: list[ExtractionResult] = []
            for job in pending_jobs:
                if job.canonical_url.endswith("/1"):
                    results.append(
                        ExtractionResult(
                            canonical_url=job.canonical_url,
                            posting=JobPosting(
                                canonical_url=job.canonical_url,
                                company=job.company,
                                title=job.title,
                                location=job.location,
                                remote_policy="remote",
                                fit_score=9,
                                match_reasons=["Python backend"],
                                skills=["Python"],
                                summary="Great backend role.",
                            ),
                            prompt_tokens=100,
                            completion_tokens=40,
                            calls_used=1,
                        )
                    )
                else:
                    results.append(
                        ExtractionResult(
                            canonical_url=job.canonical_url,
                            error="Malformed LLM output: invalid JSON",
                            prompt_tokens=80,
                            completion_tokens=10,
                            calls_used=1,
                        )
                    )
            return results

    monkeypatch.setattr("src.cli.LLMClient", FakeLLMClient)

    first = runner.invoke(app, ["run", "--config", str(cfg)])
    assert first.exit_code == 0
    assert "Discovered: 3" in first.stdout
    assert "Filtered out: 1" in first.stdout
    assert "Extracted: 1" in first.stdout
    assert "Failed: 1" in first.stdout
    assert "Tokens (prompt/completion): 180 / 50" in first.stdout
    assert "FAILED URL: https://boards.greenhouse.io/acme/jobs/3" in first.output

    today_str = datetime.now(UTC).date().isoformat()
    digest_file = out_dir / f"{today_str}.md"
    assert digest_file.exists()
    digest_text = digest_file.read_text(encoding="utf-8")
    assert "### [9/10] Backend Engineer — acme" in digest_text
    assert "## Failed Extractions" in digest_text
    assert "180 / 50" in digest_text

    # Second run on the same day should deduplicate all 3 URLs and make 0 LLM calls.
    failing_llm = MagicMock(side_effect=AssertionError("LLM should not be called on duplicates"))
    monkeypatch.setattr("src.cli.LLMClient", failing_llm)

    second = runner.invoke(app, ["run", "--config", str(cfg)])
    assert second.exit_code == 0
    assert "Duplicates skipped: 3" in second.stdout
    assert "Extracted: 0" in second.stdout
    assert "Tokens (prompt/completion): 0 / 0" in second.stdout
    failing_llm.assert_not_called()


def test_cli_run_missing_llm_config_exits_nonzero(tmp_path: Path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path)
    db_file = tmp_path / "jobs.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("LLM_MODEL", "")

    jobs = [_make_job("https://boards.greenhouse.io/acme/jobs/1", "Backend Engineer")]
    monkeypatch.setattr("src.cli.fetch_all_ats", lambda *args, **kwargs: (jobs, []))

    result = runner.invoke(app, ["run", "--config", str(cfg)])
    assert result.exit_code == 1
    assert "ERROR:" in result.output


def test_cli_run_scrapes_only_unseen_prefiltered_searxng_urls(tmp_path: Path, monkeypatch) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "\n".join(
            [
                "target_roles:",
                '  - "Backend Engineer"',
                "filters:",
                "  include_title_keywords:",
                '    - "backend"',
                "  exclude_title_keywords:",
                '    - "intern"',
                "  allow_empty_location: true",
                "searxng:",
                "  enabled: true",
                "  queries:",
                '    - "backend engineer"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    db_file = tmp_path / "jobs.db"
    out_dir = tmp_path / "output"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test-key")

    seen_job = _make_job("https://careers.seen.com/backend", "Backend Engineer")
    with Database(db_file) as db:
        db.record_job(seen_job, status="discovered")
        db.mark_status(seen_job.canonical_url, status="filtered_out", error="already_seen")

    sx_filtered = _make_job("https://careers.foo.com/intern", "Backend Intern")
    sx_filtered = sx_filtered.model_copy(update={"source": "searxng"})
    sx_ok = _make_job("https://careers.bar.com/backend", "Senior Backend Engineer")
    sx_ok = sx_ok.model_copy(update={"source": "searxng"})
    sx_seen = seen_job.model_copy(update={"source": "searxng"})

    monkeypatch.setattr("src.cli.fetch_all_ats", lambda *args, **kwargs: ([], []))
    monkeypatch.setattr(
        "src.cli.fetch_all_searxng",
        lambda *args, **kwargs: ([sx_seen, sx_filtered, sx_ok], []),
    )

    scraped_urls: list[str] = []

    def fake_scrape_jobs(jobs_to_scrape, **kwargs):
        scraped_urls.extend(j.canonical_url for j in jobs_to_scrape)
        return [
            j.model_copy(
                update={
                    "description_text": (
                        "Scraped Markdown: Senior Backend Engineer role building reliable Python APIs, "
                        "distributed workers, and SQLite/PostgreSQL data pipelines remotely."
                    )
                }
            )
            for j in jobs_to_scrape
        ], []

    monkeypatch.setattr("src.cli.scrape_jobs", fake_scrape_jobs)

    class FakeLLMClient:
        def __init__(self, env, app_cfg) -> None:
            pass

        def extract_batch(self, pending_jobs: list[RawJob]) -> list[ExtractionResult]:
            return [
                ExtractionResult(
                    canonical_url=job.canonical_url,
                    posting=JobPosting(
                        canonical_url=job.canonical_url,
                        company=job.company,
                        title=job.title,
                        location=job.location,
                        remote_policy="remote",
                        fit_score=8,
                        summary=f"Extracted from: {job.description_text}",
                    ),
                    prompt_tokens=90,
                    completion_tokens=30,
                    calls_used=1,
                )
                for job in pending_jobs
            ]

    monkeypatch.setattr("src.cli.LLMClient", FakeLLMClient)

    result = runner.invoke(app, ["run", "--config", str(cfg)])
    assert result.exit_code == 0
    assert scraped_urls == ["https://careers.bar.com/backend"]
    assert "Duplicates skipped: 1" in result.stdout
    assert "Filtered out: 1" in result.stdout
    assert "Extracted: 1" in result.stdout


def test_cli_run_marks_triage_rejected_as_filtered_out(tmp_path: Path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path)
    db_file = tmp_path / "jobs.db"
    out_dir = tmp_path / "output"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test-key")
    monkeypatch.setenv("TRIAGE_MODEL", "triage-mini")

    jobs = [_make_job("https://boards.greenhouse.io/acme/jobs/1", "Backend Engineer")]
    monkeypatch.setattr("src.cli.fetch_all_ats", lambda *args, **kwargs: (jobs, []))

    class TriageRejectLLMClient:
        def __init__(self, env, app_cfg) -> None:
            pass

        def extract_batch(self, pending_jobs: list[RawJob]) -> list[ExtractionResult]:
            return [
                ExtractionResult(
                    canonical_url=job.canonical_url,
                    filtered_out_reason="llm_triage_rejected:relevant=False,score=2",
                    prompt_tokens=40,
                    completion_tokens=10,
                    calls_used=1,
                )
                for job in pending_jobs
            ]

    monkeypatch.setattr("src.cli.LLMClient", TriageRejectLLMClient)

    result = runner.invoke(app, ["run", "--config", str(cfg)])
    assert result.exit_code == 0
    assert "Filtered out: 1" in result.stdout
    assert "Extracted: 0" in result.stdout
    assert "Failed: 0" in result.stdout

    with Database(db_file) as db:
        summary = db.get_stats()
        assert summary["by_status"] == {"filtered_out": 1}


def test_cli_run_sources_ats_skips_other_fetchers(tmp_path: Path, monkeypatch) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
target_roles: ["Backend Engineer"]
filters:
  include_title_keywords: ["backend"]
  allow_empty_location: true
ats_boards:
  greenhouse: ["acme"]
telegram:
  enabled: true
  channels: ["tech_jobs"]
portals:
  enabled: true
searxng:
  enabled: true
  queries: ["backend"]
""",
        encoding="utf-8",
    )
    db_file = tmp_path / "jobs.db"
    out_dir = tmp_path / "output"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("OUTPUT_DIR", str(out_dir))

    ats_mock = MagicMock(return_value=([_make_job("https://boards.greenhouse.io/acme/jobs/1", "Backend Engineer")], []))
    tg_mock = MagicMock(side_effect=AssertionError("telegram should be skipped"))
    portal_mock = MagicMock(side_effect=AssertionError("portals should be skipped"))
    sx_mock = MagicMock(side_effect=AssertionError("searxng should be skipped"))

    monkeypatch.setattr("src.cli.fetch_all_ats", ats_mock)
    monkeypatch.setattr("src.cli.fetch_all_telegram", tg_mock)
    monkeypatch.setattr("src.cli.fetch_all_portals", portal_mock)
    monkeypatch.setattr("src.cli.fetch_all_searxng", sx_mock)

    result = runner.invoke(app, ["run", "--config", str(cfg), "--dry-run", "--sources", "ats"])
    assert result.exit_code == 0, result.output
    assert "Discovered: 1" in result.stdout
    ats_mock.assert_called_once()
    tg_mock.assert_not_called()
    portal_mock.assert_not_called()
    sx_mock.assert_not_called()


def test_cli_run_exits_gracefully_when_pipeline_lock_held(tmp_path: Path, monkeypatch) -> None:
    from src.apply.lock import pipeline_lock

    cfg = _write_test_config(tmp_path)
    db_file = tmp_path / "jobs.db"
    lock_file = tmp_path / ".pipeline.lock"
    monkeypatch.setenv("DB_PATH", str(db_file))

    ats_mock = MagicMock(side_effect=AssertionError("should not fetch when lock is held"))
    monkeypatch.setattr("src.cli.fetch_all_ats", ats_mock)

    with pipeline_lock(lock_file) as acquired:
        assert acquired is True
        # Re-open same lock from another file descriptor inside CLI run -> non-blocking fails cleanly
        res = runner.invoke(app, ["run", "--config", str(cfg), "--dry-run"])
        assert res.exit_code == 0
        assert "pipeline lock" in res.output.lower()
        ats_mock.assert_not_called()


def test_cli_run_post_scrape_rejects_dead_searxng_pages(tmp_path: Path, monkeypatch) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
target_roles: ["Backend Intern"]
filters:
  include_title_keywords: ["intern"]
  allow_empty_location: true
  exclude_content_patterns: ["convention de stage"]
searxng:
  enabled: true
  queries: ["backend intern"]
""",
        encoding="utf-8",
    )
    db_file = tmp_path / "jobs.db"
    out_dir = tmp_path / "output"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test-key")

    sx_job = RawJob(
        canonical_url="https://apply.workable.com/acme/j/123",
        dedup_hash=compute_dedup_hash("acme", "Backend Intern", ""),
        source="searxng",
        company="acme",
        title="Backend Intern",
        location="",
        description_text="Snippet",
    )
    dead_scraped = sx_job.model_copy(
        update={
            "description_text": (
                "This job is no longer available. Please explore other open positions "
                "on our careers portal and check back later for new internship cohorts."
            )
        }
    )

    monkeypatch.setattr("src.cli.fetch_all_searxng", lambda *args, **kwargs: ([sx_job], []))
    monkeypatch.setattr("src.cli.scrape_jobs", lambda *args, **kwargs: ([dead_scraped], []))
    llm_cls = MagicMock()
    monkeypatch.setattr("src.cli.LLMClient", llm_cls)

    res = runner.invoke(app, ["run", "--config", str(cfg), "--sources", "searxng"])
    assert res.exit_code == 0, res.output
    assert "Filtered out: 1" in res.stdout
    assert "Extracted: 0" in res.stdout
    llm_cls.assert_not_called()

    with Database(db_file) as db:
        row = db.conn.execute(
            "SELECT status, error FROM seen_jobs WHERE canonical_url = ?",
            (sx_job.canonical_url,),
        ).fetchone()
        assert row is not None
        assert row["status"] == "filtered_out"
        assert "no longer available" in (row["error"] or "").lower()


def test_cli_run_deduplicates_telegram_with_seen_outbound_ats_url(tmp_path: Path, monkeypatch) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
target_roles: ["Backend Intern"]
filters:
  include_title_keywords: ["intern"]
  allow_empty_location: true
ats_boards:
  workable: ["lamdax"]
telegram:
  enabled: true
  channels: ["cs_internships"]
""",
        encoding="utf-8",
    )
    db_file = tmp_path / "jobs.db"
    monkeypatch.setenv("DB_PATH", str(db_file))

    workable_url = "https://apply.workable.com/lamdax/j/ABC123"
    ats_job = RawJob(
        canonical_url=workable_url,
        dedup_hash=compute_dedup_hash("lamdax", "Software Intern", "Remote"),
        source="workable",
        company="lamdax",
        title="Software Intern",
        location="Remote",
        description_text="Workable posting",
    )
    tg_job = RawJob(
        canonical_url="https://t.me/cs_internships/999",
        dedup_hash=compute_dedup_hash("lamdax", "LamdaX Remote Internship", ""),
        source="telegram",
        company="lamdax",
        title="LamdaX Remote Internship",
        location="",
        description_text=f"Apply here:\n{workable_url}/?utm_source=tg",
    )

    monkeypatch.setattr("src.cli.fetch_all_ats", lambda *args, **kwargs: ([ats_job], []))
    monkeypatch.setattr("src.cli.fetch_all_telegram", lambda *args, **kwargs: ([tg_job], []))

    res = runner.invoke(app, ["run", "--config", str(cfg), "--dry-run", "--sources", "ats,telegram"])
    assert res.exit_code == 0, res.output
    assert "Discovered: 2" in res.stdout
    assert "Duplicates skipped: 1" in res.stdout
    assert "Candidates kept: 1" in res.stdout
