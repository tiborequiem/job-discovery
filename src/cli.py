"""CLI entrypoint for the Daily Job Discovery Pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import httpx
import typer

from src.config import load_settings
from src.db import Database
from src.digest import write_daily_digest
from src.filters import passes_prefilter
from src.llm import LLMClient, LLMConfigError
from src.models import RawJob, RunStats
from src.sources.ats import FETCHERS, fetch_all_ats
from src.sources.portals import fetch_all_portals
from src.sources.scraper import scrape_jobs
from src.sources.searxng import fetch_all_searxng
from src.sources.telegram import fetch_all_telegram

logger = logging.getLogger(__name__)

app = typer.Typer(
    name="job-discovery",
    help="Lightweight, deterministic, once-a-day job discovery CLI.",
    no_args_is_help=True,
)


@app.command()
def run(
    config_path: Path = typer.Option(Path("config.yaml"), "--config", help="Path to config.yaml."),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Run ATS discovery, SQLite dedup, and pre-filtering without LLM calls.",
    ),
) -> None:
    """Execute the daily batch discovery pipeline."""
    env, app_cfg = load_settings(config_path=config_path)
    failed_urls: list[str] = []
    digest_path: Path | None = None

    with Database(env.db_path) as db:
        run_id = None if dry_run else db.start_run()
        stats = RunStats(run_id=run_id)

        jobs, source_errors = fetch_all_ats(
            app_cfg.ats_boards,
            timeout_seconds=env.request_timeout_seconds,
        )
        if app_cfg.telegram.enabled:
            tg_jobs, tg_errors = fetch_all_telegram(
                app_cfg.telegram,
                timeout_seconds=env.request_timeout_seconds,
            )
            jobs.extend(tg_jobs)
            source_errors.extend(tg_errors)
        if app_cfg.portals.enabled:
            portal_jobs, portal_errors = fetch_all_portals(
                app_cfg.portals,
                is_seen=db.is_seen,
                should_enrich=lambda job: (
                    not db.is_seen(job.canonical_url, job.dedup_hash)
                    and passes_prefilter(job, app_cfg.filters)[0]
                ),
                timeout_seconds=env.request_timeout_seconds,
            )
            jobs.extend(portal_jobs)
            source_errors.extend(portal_errors)
        if app_cfg.searxng.enabled:
            sx_jobs, sx_errors = fetch_all_searxng(
                app_cfg.searxng,
                env.searxng_base_url,
                timeout_seconds=env.request_timeout_seconds,
            )
            jobs.extend(sx_jobs)
            source_errors.extend(sx_errors)

        stats.discovered_count = len(jobs)
        stats.failed_count = len(source_errors)

        kept: list[RawJob] = []
        batch_urls: set[str] = set()
        batch_hashes: set[str] = set()
        for job in jobs:
            if (
                job.canonical_url in batch_urls
                or job.dedup_hash in batch_hashes
                or db.is_seen(job.canonical_url, job.dedup_hash)
            ):
                stats.skipped_duplicate_count += 1
                continue

            batch_urls.add(job.canonical_url)
            batch_hashes.add(job.dedup_hash)

            passed, reason = passes_prefilter(job, app_cfg.filters)
            if not passed:
                stats.filtered_out_count += 1
                if not dry_run:
                    db.record_job(job, status="filtered_out", error=reason)
                continue

            kept.append(job)

        if not dry_run:
            ats_kept = [j for j in kept if j.source != "searxng"]
            non_ats_kept = [j for j in kept if j.source == "searxng"]

            for job in ats_kept:
                db.record_job(job, status="discovered")

            if non_ats_kept:
                firecrawl_is_cloud = env.firecrawl_base_url.strip().rstrip("/") in {
                    "https://api.firecrawl.dev/v1",
                    "https://api.firecrawl.dev/v2",
                }
                if firecrawl_is_cloud and not env.firecrawl_api_key.strip():
                    msg = (
                        f"Skipping Firecrawl /scrape for {len(non_ats_kept)} non-ATS URL(s): "
                        "set FIRECRAWL_API_KEY in .env or point FIRECRAWL_BASE_URL to a self-hosted Firecrawl instance."
                    )
                    logger.warning(msg)
                    source_errors.append(msg)
                else:
                    scraped_jobs, scrape_failures = scrape_jobs(
                        non_ats_kept,
                        firecrawl_base_url=env.firecrawl_base_url,
                        firecrawl_api_key=env.firecrawl_api_key,
                        concurrency=app_cfg.limits.scraper_concurrency,
                        timeout_seconds=env.request_timeout_seconds,
                        blocked_domains=app_cfg.searxng.blocked_domains,
                    )
                    for job in scraped_jobs:
                        db.record_job(job, status="discovered")
                    for job, err in scrape_failures:
                        db.record_job(job, status="failed", error=err)
                        stats.failed_count += 1
                        failed_urls.append(f"{job.canonical_url} ({err})")

        if not dry_run:
            pending_jobs = db.get_jobs_by_status(
                "discovered",
                limit=env.max_llm_calls_per_run,
            )
            if pending_jobs:
                try:
                    llm = LLMClient(env, app_cfg)
                except LLMConfigError as exc:
                    db.finish_run(stats)
                    typer.echo(f"ERROR: {exc}", err=True)
                    raise typer.Exit(code=1) from exc

                results = llm.extract_batch(pending_jobs)
                for res in results:
                    stats.prompt_tokens += res.prompt_tokens
                    stats.completion_tokens += res.completion_tokens
                    if res.ok and res.posting is not None:
                        db.mark_status(
                            res.canonical_url,
                            status="extracted",
                            posting=res.posting,
                        )
                        stats.extracted_count += 1
                    elif res.rejected_by_triage:
                        db.mark_status(
                            res.canonical_url,
                            status="filtered_out",
                            error=res.filtered_out_reason,
                        )
                        stats.filtered_out_count += 1
                    else:
                        db.mark_status(
                            res.canonical_url,
                            status="failed",
                            error=res.error,
                            increment_retry=True,
                        )
                        stats.failed_count += 1
                        failed_urls.append(f"{res.canonical_url} ({res.error})")

            db.finish_run(stats)
            digest_path = write_daily_digest(db, env.output_dir)

    logger.info(
        "Run complete: discovered=%d skipped_duplicates=%d filtered_out=%d "
        "extracted=%d failed=%d prompt_tokens=%d completion_tokens=%d",
        stats.discovered_count,
        stats.skipped_duplicate_count,
        stats.filtered_out_count,
        stats.extracted_count,
        stats.failed_count,
        stats.prompt_tokens,
        stats.completion_tokens,
    )

    typer.echo(
        f"Discovered: {stats.discovered_count} | "
        f"Duplicates skipped: {stats.skipped_duplicate_count} | "
        f"Filtered out: {stats.filtered_out_count} | "
        f"Candidates kept: {len(kept)} | "
        f"Extracted: {stats.extracted_count} | "
        f"Failed: {stats.failed_count}"
    )
    typer.echo(
        f"Tokens (prompt/completion): {stats.prompt_tokens} / {stats.completion_tokens}"
    )
    if digest_path is not None:
        typer.echo(f"Digest written: {digest_path}")

    for err in source_errors:
        typer.echo(f"ERROR: {err}", err=True)
    for failed_url in failed_urls:
        typer.echo(f"FAILED URL: {failed_url}", err=True)


@app.command("test-source")
def test_source(
    provider: Literal["greenhouse", "lever", "ashby", "workable", "bamboohr"] = typer.Argument(
        ..., help="ATS provider name."
    ),
    slug: str = typer.Argument(..., help="Company board slug."),
    limit: int = typer.Option(5, "--limit", min=1, help="Max sample titles to display."),
) -> None:
    """Test fetching a single public ATS board without writing to SQLite."""
    fetcher = FETCHERS[provider]
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        jobs = fetcher(client, slug)

    typer.echo(f"Fetched {len(jobs)} jobs from {provider}/{slug}.")
    for job in jobs[:limit]:
        loc = job.location or "Unspecified"
        typer.echo(f"- {job.title} ({loc}) -> {job.canonical_url}")


@app.command()
def stats(
    config_path: Path = typer.Option(Path("config.yaml"), "--config", help="Path to config.yaml."),
) -> None:
    """Show job status counts and token totals stored in SQLite."""
    env, _ = load_settings(config_path=config_path)
    with Database(env.db_path) as db:
        summary = db.get_stats()

    typer.echo(f"Database: {env.db_path}")
    typer.echo(f"Total jobs tracked: {summary['total_jobs']}")
    typer.echo(f"Total runs: {summary['total_runs']}")
    typer.echo(f"Status breakdown: {summary['by_status']}")
    typer.echo(
        f"Tokens (prompt/completion): "
        f"{summary['total_prompt_tokens']} / {summary['total_completion_tokens']}"
    )


if __name__ == "__main__":
    app()
