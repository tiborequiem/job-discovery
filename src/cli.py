"""CLI entrypoint for the Daily Job Discovery Pipeline."""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Literal

import httpx
import typer

from src.apply.base import ApplyOutcome, detect_ats_type, get_adapter
from src.apply.browser import launch_apply_context
from src.apply.lock import pipeline_lock
from src.apply.mapper import map_fields
from src.apply.notify import notify_application_event
from src.apply.profile import AnswersBank, CandidateProfile, load_answers_bank, load_candidate_profile
from src.apply.tailor import tailor_resume_for_job
from src.config import AppConfig, EnvSettings, load_settings
from src.db import Database
from src.digest import write_daily_digest
from src.filters import passes_post_scrape_filter, passes_prefilter
from src.llm import LLMClient, LLMConfigError
from src.models import RawJob, RunStats
from src.sources.ats import FETCHERS, fetch_all_ats
from src.sources.portals import fetch_all_portals
from src.sources.scraper import scrape_jobs
from src.sources.searxng import fetch_all_searxng
from src.sources.telegram import extract_outbound_job_urls, fetch_all_telegram

logger = logging.getLogger(__name__)

app = typer.Typer(
    name="job-discovery",
    help="Lightweight, deterministic, once-a-day job discovery CLI.",
    no_args_is_help=True,
)


VALID_DISCOVERY_SOURCES = frozenset({"ats", "portals", "telegram", "searxng"})


def _parse_sources_arg(sources: str | None) -> set[str]:
    if not sources or not sources.strip():
        return set(VALID_DISCOVERY_SOURCES)
    parsed = {item.strip().lower() for item in sources.split(",") if item.strip()}
    unknown = parsed - VALID_DISCOVERY_SOURCES
    if unknown:
        raise typer.BadParameter(
            f"Unknown source(s): {', '.join(sorted(unknown))}. "
            f"Valid values: {', '.join(sorted(VALID_DISCOVERY_SOURCES))}."
        )
    if not parsed:
        return set(VALID_DISCOVERY_SOURCES)
    return parsed


def _resolve_lock_path(db_path: Path) -> Path:
    if str(db_path) == ":memory:":
        return Path("data/.pipeline.lock")
    return db_path.parent / ".pipeline.lock"


def _enqueue_eligible_jobs(db: Database, app_cfg: AppConfig) -> tuple[int, int, dict[str, int]]:
    apply_cfg = app_cfg.apply
    allowed_ats = {item.strip().lower() for item in apply_cfg.allowed_ats}
    allow_generic = "generic" in allowed_ats

    enqueued = 0
    skipped = 0
    skip_reasons: dict[str, int] = {}

    candidates = db.get_apply_candidates(
        min_fit_score=apply_cfg.min_fit_score,
        require_no_red_flags=apply_cfg.require_no_red_flags,
    )
    for job in candidates:
        ats_type = detect_ats_type(
            job["canonical_url"],
            source=job.get("source", ""),
            allow_generic=allow_generic,
        )
        if ats_type is None or ats_type not in allowed_ats:
            skipped += 1
            reason = "unsupported_ats"
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
            continue

        added, reason = db.enqueue_application(
            canonical_url=job["canonical_url"],
            company=job["company"],
            apply_url=job["canonical_url"],
            ats_type=ats_type,
            company_cooldown_days=apply_cfg.company_cooldown_days,
        )
        if added:
            enqueued += 1
        else:
            skipped += 1
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

    return enqueued, skipped, skip_reasons


def _process_apply_queue(
    db: Database,
    env: EnvSettings,
    app_cfg: AppConfig,
    profile: CandidateProfile,
    bank: AnswersBank,
    *,
    limit: int,
    dry_run: bool,
    ats: str | None = None,
    url: str | None = None,
) -> tuple[dict[str, int], list[str], str | None]:
    apply_cfg = app_cfg.apply
    allowed_ats = {item.strip().lower() for item in apply_cfg.allowed_ats}
    counts = {
        "dry_run_ready": 0,
        "submitted": 0,
        "needs_human": 0,
        "failed": 0,
        "skipped": 0,
    }
    lines: list[str] = []

    submitted_today = db.count_submitted_today()
    remaining_daily = apply_cfg.max_applies_per_day - submitted_today
    if remaining_daily <= 0:
        return (
            counts,
            lines,
            f"Daily auto-apply cap reached ({submitted_today}/{apply_cfg.max_applies_per_day}). "
            "No applications processed.",
        )

    effective_limit = min(limit, remaining_daily)
    queued = db.get_queued_applications(
        limit=effective_limit,
        ats_type=ats,
        canonical_url=url,
    )
    if not queued:
        return (
            counts,
            lines,
            "No matching queued applications found. Run `job-discovery apply-queue` first.",
        )

    for idx, app_row in enumerate(queued):
        app_id = int(app_row["id"])
        ats_type = str(app_row["ats_type"]).lower()
        if ats_type not in allowed_ats:
            reason = f"ATS '{ats_type}' not in allowed_ats"
            db.update_application(app_id, status="skipped", error=reason)
            counts["skipped"] += 1
            lines.append(f"- #{app_id} [{app_row['company_norm']}] -> skipped ({reason})")
            continue

        try:
            adapter = get_adapter(ats_type)
        except ValueError as exc:
            reason = str(exc)
            db.update_application(app_id, status="skipped", error=reason)
            counts["skipped"] += 1
            lines.append(f"- #{app_id} [{app_row['company_norm']}] -> skipped ({reason})")
            continue

        db.update_application(app_id, status="filling")
        artifact_dir = apply_cfg.artifacts_dir / str(app_id)
        effective_resume_path = profile.resume_path
        if apply_cfg.tailor_resume:
            posting = db.get_extracted_posting(app_row["canonical_url"])
            effective_resume_path = tailor_resume_for_job(
                posting,
                apply_cfg.master_resume_path,
                artifact_dir / "tailored_resume.pdf",
                env,
                app_cfg,
                fallback_resume_path=profile.resume_path,
            )
        effective_profile = (
            profile
            if effective_resume_path == profile.resume_path
            else profile.model_copy(update={"resume_path": effective_resume_path})
        )

        try:
            target_url = adapter.normalize_apply_url(app_row["apply_url"])
            with launch_apply_context(
                apply_cfg.browser_profile_dir,
                headless=env.apply_headless,
                channel=env.apply_browser_channel,
            ) as (_context, page):
                timeout_ms = int(env.request_timeout_seconds * 1000)
                page.goto(target_url, wait_until="domcontentloaded", timeout=timeout_ms)
                outcome = adapter.run(
                    page,
                    effective_profile,
                    bank,
                    map_fields,
                    dry_run=dry_run,
                    artifact_dir=artifact_dir,
                    min_dwell_seconds=apply_cfg.min_dwell_seconds,
                    env=env,
                )
        except Exception as exc:
            logger.exception("Apply failed for app_id=%d (%s)", app_id, app_row["apply_url"])
            outcome = ApplyOutcome(status="failed", error=str(exc))

        db.update_application(
            app_id,
            status=outcome.status,
            resume_path=str(effective_resume_path),
            answers_json=json.dumps(outcome.answers),
            pending_question=outcome.pending_question,
            screenshot_path=outcome.screenshot_path,
            error=outcome.error,
        )
        if outcome.status == "submitted":
            db.set_user_status(app_row["canonical_url"], "applied")

        enriched_record = db.get_application(app_id) or app_row
        notify_application_event(enriched_record, outcome, env, apply_cfg)

        counts[outcome.status] += 1
        detail = outcome.pending_question or outcome.error or outcome.screenshot_path or outcome.status
        lines.append(f"- #{app_id} [{app_row['company_norm']}] ({ats_type}) -> {outcome.status} ({detail})")

        if not dry_run and outcome.status == "submitted" and idx < len(queued) - 1:
            low, high = apply_cfg.inter_apply_delay_range
            time.sleep(random.uniform(low, high))

    return counts, lines, None


@app.command()
def run(
    config_path: Path = typer.Option(Path("config.yaml"), "--config", help="Path to config.yaml."),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Run discovery, SQLite dedup, and pre-filtering without LLM calls or DB writes.",
    ),
    sources: str | None = typer.Option(
        None,
        "--sources",
        help="Optional comma-separated sources from: ats,portals,telegram,searxng.",
    ),
    auto_queue: bool = typer.Option(
        False,
        "--auto-queue",
        help="Enqueue eligible extracted jobs for auto-apply after discovery completes.",
    ),
    auto_apply: bool = typer.Option(
        False,
        "--auto-apply",
        help="Process queued applications immediately after discovery/enqueueing.",
    ),
    live: bool = typer.Option(
        False,
        "--live",
        help="Unlock live submission when --auto-apply is enabled (defaults to dry-run apply safety).",
    ),
) -> None:
    """Execute the daily or fast-cadence discovery pipeline (with optional auto-queue/auto-apply)."""
    selected_sources = _parse_sources_arg(sources)
    env, app_cfg = load_settings(config_path=config_path)

    with pipeline_lock(_resolve_lock_path(env.db_path)) as acquired:
        if not acquired:
            typer.echo("Another job-discovery run holds the pipeline lock; exiting cleanly.")
            return

        failed_urls: list[str] = []
        digest_path: Path | None = None
        enqueued_count: int | None = None
        skipped_queue_count: int | None = None
        apply_summary: tuple[dict[str, int], list[str], str | None] | None = None

        with Database(env.db_path) as db:
            run_id = None if dry_run else db.start_run()
            stats = RunStats(run_id=run_id)

            jobs: list[RawJob] = []
            source_errors: list[str] = []

            if "ats" in selected_sources:
                ats_jobs, ats_errors = fetch_all_ats(
                    app_cfg.ats_boards,
                    timeout_seconds=env.request_timeout_seconds,
                )
                jobs.extend(ats_jobs)
                source_errors.extend(ats_errors)
            if "telegram" in selected_sources and app_cfg.telegram.enabled:
                tg_jobs, tg_errors = fetch_all_telegram(
                    app_cfg.telegram,
                    timeout_seconds=env.request_timeout_seconds,
                )
                jobs.extend(tg_jobs)
                source_errors.extend(tg_errors)
            if "portals" in selected_sources and app_cfg.portals.enabled:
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
            if "searxng" in selected_sources and app_cfg.searxng.enabled:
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

                # Deduplicate Telegram posts pointing at an ATS/board URL already seen.
                if job.source == "telegram":
                    outbound_urls = extract_outbound_job_urls(job.description_text)
                    if any(url in batch_urls or db.is_seen(url) for url in outbound_urls):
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
                            post_ok, post_reason = passes_post_scrape_filter(job, app_cfg.filters)
                            if not post_ok:
                                db.record_job(job, status="filtered_out", error=post_reason)
                                stats.filtered_out_count += 1
                                continue
                            db.record_job(job, status="discovered")
                        for job, err in scrape_failures:
                            db.record_job(job, status="failed", error=err)
                            stats.failed_count += 1
                            failed_urls.append(f"{job.canonical_url} ({err})")

                pending_jobs = db.get_jobs_by_status(
                    "discovered",
                    limit=env.max_llm_calls_per_run,
                )
                if pending_jobs:
                    feedback = db.get_feedback_examples()
                    has_feedback = bool(feedback["positive"] or feedback["negative"])
                    try:
                        llm = (
                            LLMClient(env, app_cfg, feedback_examples=feedback)
                            if has_feedback
                            else LLMClient(env, app_cfg)
                        )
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
                digest_path = write_daily_digest(
                    db,
                    env.output_dir,
                    failed_sources=source_errors or None,
                )

                if auto_queue:
                    enqueued_count, skipped_queue_count, _ = _enqueue_eligible_jobs(db, app_cfg)

                if auto_apply:
                    apply_dry_run = not live
                    try:
                        profile = load_candidate_profile(app_cfg.apply.profile_path)
                        bank = load_answers_bank(app_cfg.apply.answers_path)
                    except (FileNotFoundError, ValueError) as exc:
                        typer.echo(f"ERROR: Auto-apply skipped ({exc})", err=True)
                    else:
                        apply_summary = _process_apply_queue(
                            db,
                            env,
                            app_cfg,
                            profile,
                            bank,
                            limit=app_cfg.apply.max_applies_per_day,
                            dry_run=apply_dry_run,
                        )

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
    if enqueued_count is not None:
        typer.echo(f"Auto-queue: enqueued={enqueued_count} | skipped={skipped_queue_count}")
    if apply_summary is not None:
        a_counts, a_lines, a_msg = apply_summary
        if a_msg:
            typer.echo(a_msg)
        else:
            mode_lbl = "live" if live else "dry-run"
            typer.echo(
                f"Auto-apply ({mode_lbl}): dry_run_ready={a_counts['dry_run_ready']} | "
                f"submitted={a_counts['submitted']} | needs_human={a_counts['needs_human']} | "
                f"failed={a_counts['failed']} | skipped={a_counts['skipped']}"
            )
            for line in a_lines:
                typer.echo(line)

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
        quality = db.get_source_quality_stats()

    typer.echo(f"Database: {env.db_path}")
    typer.echo(f"Total jobs tracked: {summary['total_jobs']}")
    typer.echo(f"Total runs: {summary['total_runs']}")
    typer.echo(f"Status breakdown: {summary['by_status']}")
    typer.echo(
        f"Tokens (prompt/completion): "
        f"{summary['total_prompt_tokens']} / {summary['total_completion_tokens']}"
    )
    if quality["by_source"]:
        typer.echo("Source signal (>=7) / noise (<=3):")
        for src, vals in quality["by_source"].items():
            typer.echo(
                f"  - {src}: extracted={vals['extracted']} | high={vals['high']} "
                f"| low={vals['low']} | hit_rate={vals['hit_rate_pct']}%"
            )
    if quality["noisy_searxng_domains"]:
        typer.echo("Noisiest SearXNG domains (score <=3):")
        for item in quality["noisy_searxng_domains"]:
            typer.echo(
                f"  - {item['domain']}: low={item['low']}/{item['total']} (high={item['high']})"
            )


@app.command("apply-queue")
def apply_queue(
    config_path: Path = typer.Option(Path("config.yaml"), "--config", help="Path to config.yaml."),
) -> None:
    """Scan extracted inbox/saved jobs matching ApplyConfig and enqueue them in SQLite."""
    env, app_cfg = load_settings(config_path=config_path)

    with Database(env.db_path) as db:
        enqueued, skipped, skip_reasons = _enqueue_eligible_jobs(db, app_cfg)

    typer.echo(f"Apply queue scan complete: enqueued={enqueued} | skipped={skipped}")
    if skip_reasons:
        breakdown = ", ".join(f"{reason}: {cnt}" for reason, cnt in sorted(skip_reasons.items()))
        typer.echo(f"Skip reasons: {breakdown}")


@app.command("apply")
def apply_jobs(
    config_path: Path = typer.Option(Path("config.yaml"), "--config", help="Path to config.yaml."),
    limit: int = typer.Option(3, "--limit", min=1, help="Maximum queued applications to process."),
    dry_run: bool = typer.Option(
        True,
        "--dry-run/--live",
        help="Fill forms and save pre-submit artifacts (--dry-run), or submit live (--live).",
    ),
    ats: str | None = typer.Option(
        None,
        "--ats",
        help="Optional ATS filter (greenhouse, lever, ashby, workable, generic).",
    ),
    url: str | None = typer.Option(
        None,
        "--url",
        help="Optional single queued canonical_url to process.",
    ),
) -> None:
    """Process queued applications across Tier 1/2 ATS adapters (dry-run by default)."""
    env, app_cfg = load_settings(config_path=config_path)
    apply_cfg = app_cfg.apply

    try:
        profile = load_candidate_profile(apply_cfg.profile_path)
        bank = load_answers_bank(apply_cfg.answers_path)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    allowed_ats = {item.strip().lower() for item in apply_cfg.allowed_ats}
    if ats and ats.strip().lower() not in allowed_ats:
        typer.echo(f"ERROR: ATS '{ats}' is not enabled in apply.allowed_ats.", err=True)
        raise typer.Exit(code=1)

    with pipeline_lock(_resolve_lock_path(env.db_path)) as acquired:
        if not acquired:
            typer.echo("Another job-discovery run holds the pipeline lock; exiting cleanly.")
            return

        with Database(env.db_path) as db:
            counts, lines, early_msg = _process_apply_queue(
                db,
                env,
                app_cfg,
                profile,
                bank,
                limit=limit,
                dry_run=dry_run,
                ats=ats,
                url=url,
            )

    if early_msg:
        typer.echo(early_msg)
        return

    mode_label = "dry-run" if dry_run else "live"
    typer.echo(
        f"Apply ({mode_label}) complete: dry_run_ready={counts['dry_run_ready']} | "
        f"submitted={counts['submitted']} | needs_human={counts['needs_human']} | "
        f"failed={counts['failed']} | skipped={counts['skipped']}"
    )
    for line in lines:
        typer.echo(line)


if __name__ == "__main__":
    app()
