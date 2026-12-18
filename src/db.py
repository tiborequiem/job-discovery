"""URL normalization, SQLite schema, deduplication, and run history."""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from pydantic import ValidationError

from src.models import JobPosting, RawJob, RunStats, UrlStatus, UserJobStatus

logger = logging.getLogger(__name__)

TRACKING_QUERY_PARAMS = frozenset({
    "gh_src",
    "lever-source",
    "ref",
    "source",
    "trk",
    "fbclid",
    "gclid",
})

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS seen_jobs (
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
    extracted_json TEXT,
    user_status TEXT NOT NULL DEFAULT 'inbox'
);

CREATE INDEX IF NOT EXISTS idx_seen_jobs_dedup_hash ON seen_jobs(dedup_hash);
CREATE INDEX IF NOT EXISTS idx_seen_jobs_status ON seen_jobs(status);
CREATE INDEX IF NOT EXISTS idx_seen_jobs_first_seen_date ON seen_jobs(first_seen_date);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    discovered_count INTEGER NOT NULL DEFAULT 0,
    skipped_duplicate_count INTEGER NOT NULL DEFAULT 0,
    filtered_out_count INTEGER NOT NULL DEFAULT 0,
    extracted_count INTEGER NOT NULL DEFAULT 0,
    failed_count INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0
);
"""


def _collapse_ws(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def normalize_url(url: str) -> str:
    """Normalize a job URL by stripping tracking parameters, fragments, and trailing slashes."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"

    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_QUERY_PARAMS
    ]
    query = urlencode(sorted(filtered_query))
    return urlunparse((scheme, netloc, path, "", query, ""))


def compute_dedup_hash(company: str, title: str, location: str = "") -> str:
    """Compute a deterministic secondary deduplication hash from normalized job identity."""
    payload = f"{_collapse_ws(company)}|{_collapse_ws(title)}|{_collapse_ws(location)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _parse_iso_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _is_in_run(first_seen_at: str | None, run: dict[str, Any] | None) -> bool:
    if not run or not first_seen_at:
        return False
    seen_dt = _parse_iso_dt(first_seen_at)
    start_dt = _parse_iso_dt(run.get("started_at"))
    if seen_dt is None or start_dt is None or seen_dt < start_dt:
        return False
    finish_dt = _parse_iso_dt(run.get("finished_at"))
    if finish_dt is not None and seen_dt > finish_dt:
        return False
    return True


class Database:
    """SQLite persistence layer for URL deduplication, job state, and run history."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row

    def __enter__(self) -> Database:
        self.init_schema()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.conn.close()

    def init_schema(self) -> None:
        """Create tables and indexes if they do not exist, migrating legacy DBs safely."""
        self.conn.executescript(SCHEMA_SQL)
        cols = {
            row["name"]
            for row in self.conn.execute("PRAGMA table_info(seen_jobs)").fetchall()
        }
        if "user_status" not in cols:
            self.conn.execute(
                "ALTER TABLE seen_jobs ADD COLUMN user_status TEXT NOT NULL DEFAULT 'inbox'"
            )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_seen_jobs_user_status ON seen_jobs(user_status)"
        )
        self.conn.commit()

    def is_seen(self, canonical_url: str, dedup_hash: str | None = None) -> bool:
        """Return True if the normalized URL or secondary dedup hash already exists."""
        norm_url = normalize_url(canonical_url)
        if dedup_hash:
            row = self.conn.execute(
                "SELECT 1 FROM seen_jobs WHERE canonical_url = ? OR dedup_hash = ? LIMIT 1",
                (norm_url, dedup_hash),
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT 1 FROM seen_jobs WHERE canonical_url = ? LIMIT 1",
                (norm_url,),
            ).fetchone()
        return row is not None

    def record_job(
        self,
        job: RawJob,
        status: UrlStatus = "discovered",
        error: str | None = None,
    ) -> bool:
        """Insert a new job record if unseen. Returns True when inserted, False if duplicate."""
        norm_url = normalize_url(job.canonical_url)
        if self.is_seen(norm_url, job.dedup_hash):
            return False

        now = _utc_now()
        now_iso = now.isoformat()
        posted_iso = job.posted_at.isoformat() if job.posted_at else None

        self.conn.execute(
            """
            INSERT INTO seen_jobs (
                canonical_url, dedup_hash, source, company, title, location,
                status, retry_count, error, posted_at,
                first_seen_at, first_seen_date, updated_at, raw_description
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                norm_url,
                job.dedup_hash,
                job.source,
                job.company,
                job.title,
                job.location,
                status,
                0,
                error,
                posted_iso,
                now_iso,
                now.date().isoformat(),
                now_iso,
                job.description_text,
            ),
        )
        self.conn.commit()
        return True

    def mark_status(
        self,
        canonical_url: str,
        status: UrlStatus,
        error: str | None = None,
        posting: JobPosting | None = None,
        increment_retry: bool = False,
    ) -> None:
        """Update job processing state and optionally store extracted structured JSON."""
        norm_url = normalize_url(canonical_url)
        now_iso = _utc_now().isoformat()
        extracted_json = posting.model_dump_json() if posting else None
        retry_delta = 1 if increment_retry else 0

        self.conn.execute(
            """
            UPDATE seen_jobs
            SET status = ?,
                error = ?,
                retry_count = retry_count + ?,
                updated_at = ?,
                extracted_json = COALESCE(?, extracted_json)
            WHERE canonical_url = ?
            """,
            (status, error, retry_delta, now_iso, extracted_json, norm_url),
        )
        self.conn.commit()

    def start_run(self) -> int:
        """Create a new run history entry and return its ID."""
        now_iso = _utc_now().isoformat()
        cursor = self.conn.execute(
            "INSERT INTO runs (started_at) VALUES (?)",
            (now_iso,),
        )
        self.conn.commit()
        return int(cursor.lastrowid)

    def finish_run(self, stats: RunStats) -> None:
        """Persist final counters and timestamps for a pipeline run."""
        if stats.run_id is None:
            raise ValueError("stats.run_id must be set before calling finish_run")

        now_iso = _utc_now().isoformat()
        self.conn.execute(
            """
            UPDATE runs
            SET finished_at = ?,
                discovered_count = ?,
                skipped_duplicate_count = ?,
                filtered_out_count = ?,
                extracted_count = ?,
                failed_count = ?,
                prompt_tokens = ?,
                completion_tokens = ?
            WHERE id = ?
            """,
            (
                now_iso,
                stats.discovered_count,
                stats.skipped_duplicate_count,
                stats.filtered_out_count,
                stats.extracted_count,
                stats.failed_count,
                stats.prompt_tokens,
                stats.completion_tokens,
                stats.run_id,
            ),
        )
        self.conn.commit()

    def get_stats(self) -> dict[str, object]:
        """Return aggregate counts by job status and recent run totals."""
        status_rows = self.conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM seen_jobs GROUP BY status"
        ).fetchall()
        by_status = {row["status"]: int(row["cnt"]) for row in status_rows}

        run_row = self.conn.execute(
            """
            SELECT COUNT(*) AS total_runs,
                   COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                   COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens
            FROM runs
            """
        ).fetchone()

        return {
            "total_jobs": sum(by_status.values()),
            "by_status": by_status,
            "total_runs": int(run_row["total_runs"]) if run_row else 0,
            "total_prompt_tokens": int(run_row["total_prompt_tokens"]) if run_row else 0,
            "total_completion_tokens": int(run_row["total_completion_tokens"]) if run_row else 0,
        }

    def get_jobs_by_status(
        self,
        status: UrlStatus,
        limit: int | None = None,
    ) -> list[RawJob]:
        """Return stored jobs with the given status, newest first."""
        sql = (
            "SELECT canonical_url, dedup_hash, source, company, title, location, "
            "posted_at, raw_description "
            "FROM seen_jobs WHERE status = ? ORDER BY first_seen_at DESC"
        )
        params: tuple[Any, ...] = (status,)
        if limit is not None:
            sql += " LIMIT ?"
            params = (status, limit)

        rows = self.conn.execute(sql, params).fetchall()
        jobs: list[RawJob] = []
        for row in rows:
            posted_at = (
                datetime.fromisoformat(row["posted_at"]) if row["posted_at"] else None
            )
            jobs.append(
                RawJob(
                    canonical_url=row["canonical_url"],
                    dedup_hash=row["dedup_hash"],
                    source=row["source"],
                    company=row["company"],
                    title=row["title"],
                    location=row["location"] or "",
                    description_text=row["raw_description"] or "",
                    posted_at=posted_at,
                )
            )
        return jobs

    def _parse_extracted_postings(self, rows: list[sqlite3.Row]) -> list[JobPosting]:
        postings: list[JobPosting] = []
        for row in rows:
            try:
                postings.append(JobPosting.model_validate_json(row["extracted_json"]))
            except ValidationError as exc:
                logger.warning(
                    "Skipping invalid extracted_json for %s: %s",
                    row["canonical_url"],
                    exc,
                )

        postings.sort(key=lambda p: (-p.fit_score, p.company.lower(), p.title.lower()))
        return postings

    def get_latest_run(self, target_date: str | None = None) -> dict[str, Any] | None:
        """Return the most recent run record, optionally scoped to `target_date` (YYYY-MM-DD)."""
        if target_date is None:
            row = self.conn.execute(
                """
                SELECT id, started_at, finished_at, discovered_count,
                       skipped_duplicate_count, filtered_out_count,
                       extracted_count, failed_count, prompt_tokens, completion_tokens
                FROM runs
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()
        else:
            row = self.conn.execute(
                """
                SELECT id, started_at, finished_at, discovered_count,
                       skipped_duplicate_count, filtered_out_count,
                       extracted_count, failed_count, prompt_tokens, completion_tokens
                FROM runs
                WHERE substr(started_at, 1, 10) = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (target_date,),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_extracted_postings_for_run(
        self,
        run: dict[str, Any],
        target_date: str | None = None,
    ) -> list[JobPosting]:
        """Return validated `JobPosting` records newly discovered during `run`."""
        if target_date is None:
            rows = self.conn.execute(
                """
                SELECT canonical_url, first_seen_at, extracted_json
                FROM seen_jobs
                WHERE status = 'extracted'
                  AND extracted_json IS NOT NULL
                """
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT canonical_url, first_seen_at, extracted_json
                FROM seen_jobs
                WHERE first_seen_date = ?
                  AND status = 'extracted'
                  AND extracted_json IS NOT NULL
                """,
                (target_date,),
            ).fetchall()

        matching_rows = [row for row in rows if _is_in_run(row["first_seen_at"], run)]
        return self._parse_extracted_postings(matching_rows)

    def get_extracted_postings(self, target_date: str) -> list[JobPosting]:
        """Return validated `JobPosting` records first seen on `target_date` (YYYY-MM-DD)."""
        rows = self.conn.execute(
            """
            SELECT canonical_url, extracted_json
            FROM seen_jobs
            WHERE first_seen_date = ?
              AND status = 'extracted'
              AND extracted_json IS NOT NULL
            """,
            (target_date,),
        ).fetchall()
        return self._parse_extracted_postings(rows)

    def get_daily_summary(self, target_date: str) -> dict[str, Any]:
        """Return status counts, failed items, and token totals for `target_date` (YYYY-MM-DD)."""
        status_rows = self.conn.execute(
            """
            SELECT status, COUNT(*) AS cnt
            FROM seen_jobs
            WHERE first_seen_date = ?
            GROUP BY status
            """,
            (target_date,),
        ).fetchall()
        by_status = {row["status"]: int(row["cnt"]) for row in status_rows}

        failed_rows = self.conn.execute(
            """
            SELECT canonical_url, company, title, error
            FROM seen_jobs
            WHERE first_seen_date = ? AND status = 'failed'
            ORDER BY updated_at DESC
            """,
            (target_date,),
        ).fetchall()
        failed_jobs = [
            {
                "canonical_url": row["canonical_url"],
                "company": row["company"],
                "title": row["title"],
                "error": row["error"] or "Unknown error",
            }
            for row in failed_rows
        ]

        run_row = self.conn.execute(
            """
            SELECT COUNT(*) AS runs_count,
                   COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                   COALESCE(SUM(completion_tokens), 0) AS completion_tokens
            FROM runs
            WHERE substr(started_at, 1, 10) = ?
            """,
            (target_date,),
        ).fetchone()

        return {
            "date": target_date,
            "by_status": by_status,
            "failed_jobs": failed_jobs,
            "runs_count": int(run_row["runs_count"]) if run_row else 0,
            "prompt_tokens": int(run_row["prompt_tokens"]) if run_row else 0,
            "completion_tokens": int(run_row["completion_tokens"]) if run_row else 0,
        }

    def set_user_status(self, canonical_url: str, user_status: UserJobStatus) -> bool:
        """Update user triage status (`inbox`, `saved`, `applied`, `hidden`) for a job."""
        norm_url = normalize_url(canonical_url)
        now_iso = _utc_now().isoformat()
        cursor = self.conn.execute(
            "UPDATE seen_jobs SET user_status = ?, updated_at = ? WHERE canonical_url = ?",
            (user_status, now_iso, norm_url),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def query_extracted_jobs(
        self,
        *,
        search: str = "",
        min_score: int = 1,
        source: str = "",
        remote_policy: str = "",
        user_status: str = "active",
        date_filter: str = "",
    ) -> dict[str, Any]:
        """Return filtered extracted jobs plus facet/status counts for the web viewer."""
        rows = self.conn.execute(
            """
            SELECT canonical_url, source, first_seen_at, first_seen_date, posted_at, updated_at,
                   user_status, extracted_json
            FROM seen_jobs
            WHERE status = 'extracted' AND extracted_json IS NOT NULL
            """
        ).fetchall()

        latest_run = self.get_latest_run()
        counts = {"active": 0, "inbox": 0, "saved": 0, "applied": 0, "hidden": 0}
        current_run_count = 0
        sources_set: set[str] = set()
        dates_set: set[str] = set()
        items: list[dict[str, Any]] = []
        q = search.strip().lower()

        for row in rows:
            try:
                posting = JobPosting.model_validate_json(row["extracted_json"])
            except ValidationError:
                continue

            u_status = row["user_status"] or "inbox"
            if u_status in counts:
                counts[u_status] += 1
            if u_status != "hidden":
                counts["active"] += 1

            is_current_run = _is_in_run(row["first_seen_at"], latest_run)
            if is_current_run and u_status != "hidden":
                current_run_count += 1

            row_source = row["source"]
            row_date = row["first_seen_date"]
            sources_set.add(row_source)
            dates_set.add(row_date)

            if user_status == "current_run":
                if not is_current_run or u_status == "hidden":
                    continue
            elif user_status == "active":
                if u_status == "hidden":
                    continue
            elif user_status and user_status != "all" and u_status != user_status:
                continue

            if posting.fit_score < min_score:
                continue
            if source and row_source != source:
                continue
            if remote_policy and posting.remote_policy != remote_policy:
                continue
            if date_filter and row_date != date_filter:
                continue
            if q:
                haystack = " ".join(
                    [
                        posting.title,
                        posting.company,
                        posting.location,
                        posting.summary,
                        " ".join(posting.skills),
                        " ".join(posting.match_reasons),
                    ]
                ).lower()
                if q not in haystack:
                    continue

            items.append(
                {
                    **posting.model_dump(),
                    "source": row_source,
                    "first_seen_date": row_date,
                    "posted_at": row["posted_at"],
                    "updated_at": row["updated_at"],
                    "user_status": u_status,
                    "is_current_run": is_current_run,
                }
            )

        items.sort(key=lambda item: (item["company"].lower(), item["title"].lower()))
        items.sort(key=lambda item: item["first_seen_date"], reverse=True)
        items.sort(key=lambda item: int(item["fit_score"]), reverse=True)
        return {
            "jobs": items,
            "counts": counts,
            "current_run": {
                "count": current_run_count,
                "run": latest_run,
            },
            "facets": {
                "sources": sorted(sources_set),
                "dates": sorted(dates_set, reverse=True),
            },
        }
