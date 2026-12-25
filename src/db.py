"""URL normalization, SQLite schema, deduplication, and run history."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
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

VALID_APPLICATION_STAGES = frozenset(
    {"applied", "assessment", "interview", "offer", "rejected"}
)
ApplicationStatus = Literal[
    "queued",
    "filling",
    "dry_run_ready",
    "needs_human",
    "submitted",
    "failed",
    "skipped",
]
VALID_APPLICATION_STATUSES = frozenset(
    {"queued", "filling", "dry_run_ready", "needs_human", "submitted", "failed", "skipped"}
)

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
    user_status TEXT NOT NULL DEFAULT 'inbox',
    applied_at TEXT,
    application_stage TEXT NOT NULL DEFAULT 'applied',
    notes TEXT NOT NULL DEFAULT ''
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

CREATE TABLE IF NOT EXISTS applications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_url TEXT NOT NULL UNIQUE,
    company_norm TEXT NOT NULL,
    apply_url TEXT NOT NULL,
    ats_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    resume_path TEXT,
    answers_json TEXT,
    pending_question TEXT,
    screenshot_path TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_applications_status ON applications(status);
CREATE INDEX IF NOT EXISTS idx_applications_company ON applications(company_norm);
"""


def _collapse_ws(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def normalize_url(url: str) -> str:
    """Normalize a job URL by stripping tracking parameters, fragments, and trailing slashes."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"

    # Collapse Arabic/English Wuzzuf internship mirrors onto a single canonical URL.
    if netloc in {"wuzzuf.net", "www.wuzzuf.net"}:
        if path.startswith("/ar/internship/"):
            netloc = "wuzzuf.net"
            path = path[3:]
        elif path.startswith("/internship/"):
            netloc = "wuzzuf.net"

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
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=5000")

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
        if "applied_at" not in cols:
            self.conn.execute("ALTER TABLE seen_jobs ADD COLUMN applied_at TEXT")
        if "application_stage" not in cols:
            self.conn.execute(
                "ALTER TABLE seen_jobs ADD COLUMN application_stage TEXT NOT NULL DEFAULT 'applied'"
            )
        if "notes" not in cols:
            self.conn.execute(
                "ALTER TABLE seen_jobs ADD COLUMN notes TEXT NOT NULL DEFAULT ''"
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

    def set_user_status(
        self,
        canonical_url: str,
        user_status: UserJobStatus,
        *,
        application_stage: str | None = None,
        notes: str | None = None,
    ) -> bool:
        """Update user triage status (`inbox`, `saved`, `applied`, `hidden`) for a job."""
        if application_stage is not None and application_stage not in VALID_APPLICATION_STAGES:
            raise ValueError(f"Invalid application_stage: {application_stage}")
        norm_url = normalize_url(canonical_url)
        now_iso = _utc_now().isoformat()
        assignments = ["user_status = ?", "updated_at = ?"]
        params: list[Any] = [user_status, now_iso]
        if user_status == "applied":
            assignments.append("applied_at = COALESCE(applied_at, ?)")
            params.append(now_iso)
        if application_stage is not None:
            assignments.append("application_stage = ?")
            params.append(application_stage)
        if notes is not None:
            assignments.append("notes = ?")
            params.append(notes)
        params.append(norm_url)
        cursor = self.conn.execute(
            f"UPDATE seen_jobs SET {', '.join(assignments)} WHERE canonical_url = ?",
            tuple(params),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def get_seen_job(self, canonical_url: str) -> dict[str, Any] | None:
        """Return a single seen_jobs record by normalized canonical_url, or None."""
        norm_url = normalize_url(canonical_url)
        row = self.conn.execute(
            """
            SELECT canonical_url, source, company, title, location, status, user_status
            FROM seen_jobs
            WHERE canonical_url = ?
            LIMIT 1
            """,
            (norm_url,),
        ).fetchone()
        return dict(row) if row is not None else None

    def get_extracted_posting(self, canonical_url: str) -> JobPosting | None:
        """Return validated `JobPosting` for `canonical_url`, or None if missing/invalid."""
        norm_url = normalize_url(canonical_url)
        row = self.conn.execute(
            "SELECT extracted_json FROM seen_jobs WHERE canonical_url = ? LIMIT 1",
            (norm_url,),
        ).fetchone()
        if row is None or not row["extracted_json"]:
            return None
        try:
            return JobPosting.model_validate_json(row["extracted_json"])
        except ValidationError:
            return None

    def _row_to_application_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        company = row["seen_company"] or row["company_norm"]
        title = row["seen_title"] or row["apply_url"]
        location = row["seen_location"] or ""
        fit_score: int | None = None
        if row["extracted_json"]:
            try:
                posting = JobPosting.model_validate_json(row["extracted_json"])
                company = posting.company or company
                title = posting.title or title
                location = posting.location or location
                fit_score = posting.fit_score
            except ValidationError:
                pass

        answers: dict[str, Any] = {}
        if row["answers_json"]:
            try:
                parsed = json.loads(row["answers_json"])
                if isinstance(parsed, dict):
                    answers = parsed
            except json.JSONDecodeError:
                answers = {}

        return {
            "id": int(row["id"]),
            "canonical_url": row["canonical_url"],
            "company": company,
            "title": title,
            "location": location,
            "fit_score": fit_score,
            "apply_url": row["apply_url"],
            "ats_type": row["ats_type"],
            "status": row["status"],
            "pending_question": row["pending_question"],
            "screenshot_path": row["screenshot_path"],
            "answers": answers,
            "error": row["error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_applications(self, status: str | None = None) -> dict[str, Any]:
        """Return joined `applications` + `seen_jobs` rows and status counts."""
        rows = self.conn.execute(
            """
            SELECT a.id, a.canonical_url, a.company_norm, a.apply_url, a.ats_type,
                   a.status, a.answers_json, a.pending_question, a.screenshot_path,
                   a.error, a.created_at, a.updated_at,
                   s.company AS seen_company, s.title AS seen_title,
                   s.location AS seen_location, s.extracted_json
            FROM applications a
            LEFT JOIN seen_jobs s ON a.canonical_url = s.canonical_url
            ORDER BY a.updated_at DESC, a.id DESC
            """
        ).fetchall()

        counts = {
            "all": 0,
            "queued": 0,
            "dry_run_ready": 0,
            "needs_human": 0,
            "submitted": 0,
            "failed": 0,
            "skipped": 0,
        }
        items: list[dict[str, Any]] = []
        status_filter = (status or "").strip().lower()

        for row in rows:
            st = row["status"]
            counts["all"] += 1
            if st in counts:
                counts[st] += 1
            if status_filter and status_filter != "all" and st != status_filter:
                continue
            items.append(self._row_to_application_dict(row))

        return {"applications": items, "counts": counts}

    def get_application(self, app_id: int) -> dict[str, Any] | None:
        """Return a single joined application record by integer `app_id`, or None."""
        row = self.conn.execute(
            """
            SELECT a.id, a.canonical_url, a.company_norm, a.apply_url, a.ats_type,
                   a.status, a.answers_json, a.pending_question, a.screenshot_path,
                   a.error, a.created_at, a.updated_at,
                   s.company AS seen_company, s.title AS seen_title,
                   s.location AS seen_location, s.extracted_json
            FROM applications a
            LEFT JOIN seen_jobs s ON a.canonical_url = s.canonical_url
            WHERE a.id = ?
            LIMIT 1
            """,
            (app_id,),
        ).fetchone()
        return self._row_to_application_dict(row) if row is not None else None

    def requeue_application(self, app_id: int) -> bool:
        """Reset an application to `queued` and clear `pending_question` and `error`."""
        now_iso = _utc_now().isoformat()
        cursor = self.conn.execute(
            """
            UPDATE applications
            SET status = 'queued',
                pending_question = NULL,
                error = NULL,
                updated_at = ?
            WHERE id = ?
            """,
            (now_iso, app_id),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def skip_application(self, app_id: int, reason: str | None = None) -> bool:
        """Mark an application `skipped` with an optional reason."""
        now_iso = _utc_now().isoformat()
        cursor = self.conn.execute(
            """
            UPDATE applications
            SET status = 'skipped',
                error = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (reason, now_iso, app_id),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def mark_application_submitted_manual(self, app_id: int) -> bool:
        """Mark an application manually submitted and sync `seen_jobs.user_status = 'applied'`."""
        row = self.conn.execute(
            "SELECT canonical_url FROM applications WHERE id = ? LIMIT 1",
            (app_id,),
        ).fetchone()
        if row is None:
            return False
        now_iso = _utc_now().isoformat()
        self.conn.execute(
            """
            UPDATE applications
            SET status = 'submitted',
                pending_question = NULL,
                error = NULL,
                updated_at = ?
            WHERE id = ?
            """,
            (now_iso, app_id),
        )
        self.conn.commit()
        self.set_user_status(row["canonical_url"], "applied")
        return True

    def set_job_meta(
        self,
        canonical_url: str,
        *,
        application_stage: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any] | None:
        """Update application stage and/or notes for a tracked job."""
        if application_stage is None and notes is None:
            raise ValueError("At least one of application_stage or notes must be provided")
        if application_stage is not None and application_stage not in VALID_APPLICATION_STAGES:
            raise ValueError(f"Invalid application_stage: {application_stage}")

        norm_url = normalize_url(canonical_url)
        now_iso = _utc_now().isoformat()
        assignments = ["updated_at = ?"]
        params: list[Any] = [now_iso]
        if application_stage is not None:
            assignments.append("application_stage = ?")
            params.append(application_stage)
        if notes is not None:
            assignments.append("notes = ?")
            params.append(notes)
        params.append(norm_url)

        cursor = self.conn.execute(
            f"UPDATE seen_jobs SET {', '.join(assignments)} WHERE canonical_url = ?",
            tuple(params),
        )
        self.conn.commit()
        if cursor.rowcount == 0:
            return None

        row = self.conn.execute(
            "SELECT canonical_url, user_status, applied_at, application_stage, notes "
            "FROM seen_jobs WHERE canonical_url = ?",
            (norm_url,),
        ).fetchone()
        if row is None:
            return None
        return {
            "canonical_url": row["canonical_url"],
            "user_status": row["user_status"] or "inbox",
            "applied_at": row["applied_at"],
            "application_stage": row["application_stage"] or "applied",
            "notes": row["notes"] or "",
        }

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
                   user_status, applied_at, application_stage, notes, raw_description, extracted_json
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
                        row["notes"] or "",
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
                    "applied_at": row["applied_at"],
                    "application_stage": row["application_stage"] or "applied",
                    "notes": row["notes"] or "",
                    "is_current_run": is_current_run,
                    "raw_description": row["raw_description"] or "",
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

    def get_apply_candidates(
        self,
        *,
        min_fit_score: int = 8,
        require_no_red_flags: bool = True,
    ) -> list[dict[str, Any]]:
        """Return extracted inbox/saved jobs eligible for auto-apply queuing."""
        rows = self.conn.execute(
            """
            SELECT canonical_url, source, company, title, location, user_status, extracted_json
            FROM seen_jobs
            WHERE status = 'extracted'
              AND extracted_json IS NOT NULL
              AND user_status IN ('inbox', 'saved')
            ORDER BY first_seen_at DESC
            """
        ).fetchall()

        candidates: list[dict[str, Any]] = []
        for row in rows:
            try:
                posting = JobPosting.model_validate_json(row["extracted_json"])
            except ValidationError:
                continue
            if posting.fit_score < min_fit_score:
                continue
            if require_no_red_flags and posting.red_flags:
                continue
            candidates.append(
                {
                    "canonical_url": row["canonical_url"],
                    "source": row["source"],
                    "company": posting.company or row["company"],
                    "title": posting.title or row["title"],
                    "location": posting.location or row["location"],
                    "fit_score": posting.fit_score,
                    "user_status": row["user_status"],
                }
            )
        candidates.sort(key=lambda c: (-int(c["fit_score"]), c["company"].lower()))
        return candidates

    def enqueue_application(
        self,
        canonical_url: str,
        company: str,
        apply_url: str,
        ats_type: str,
        *,
        company_cooldown_days: int = 14,
    ) -> tuple[bool, str]:
        """Enqueue a job for auto-apply if unseen in `applications` and outside company cooldown."""
        norm_url = normalize_url(canonical_url)
        company_norm = _collapse_ws(company)

        existing = self.conn.execute(
            "SELECT status FROM applications WHERE canonical_url = ? LIMIT 1",
            (norm_url,),
        ).fetchone()
        if existing is not None:
            return False, f"already_in_queue ({existing['status']})"

        if company_cooldown_days > 0 and company_norm:
            cutoff = _utc_now() - timedelta(days=company_cooldown_days)
            recent_submitted = self.conn.execute(
                """
                SELECT updated_at
                FROM applications
                WHERE company_norm = ? AND status = 'submitted'
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (company_norm,),
            ).fetchone()
            if recent_submitted is not None:
                submitted_dt = _parse_iso_dt(recent_submitted["updated_at"])
                if submitted_dt is not None and submitted_dt >= cutoff:
                    return False, f"company_cooldown ({company_cooldown_days}d)"

        now_iso = _utc_now().isoformat()
        self.conn.execute(
            """
            INSERT INTO applications (
                canonical_url, company_norm, apply_url, ats_type, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 'queued', ?, ?)
            """,
            (norm_url, company_norm, apply_url.strip(), ats_type.strip().lower(), now_iso, now_iso),
        )
        self.conn.commit()
        return True, "queued"

    def get_queued_applications(
        self,
        limit: int = 10,
        *,
        ats_type: str | None = None,
        canonical_url: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return oldest queued applications first, optionally filtered by ATS or URL."""
        clauses = ["status = 'queued'"]
        params: list[Any] = []
        if ats_type:
            clauses.append("ats_type = ?")
            params.append(ats_type.strip().lower())
        if canonical_url:
            clauses.append("canonical_url = ?")
            params.append(normalize_url(canonical_url))
        params.append(limit)

        sql = (
            "SELECT id, canonical_url, company_norm, apply_url, ats_type, status, "
            "resume_path, answers_json, pending_question, screenshot_path, "
            "error, created_at, updated_at "
            f"FROM applications WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at ASC, id ASC LIMIT ?"
        )
        rows = self.conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def count_submitted_today(self) -> int:
        """Return number of applications marked `submitted` during the current UTC date."""
        today_utc = _utc_now().date().isoformat()
        row = self.conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM applications
            WHERE status = 'submitted' AND substr(updated_at, 1, 10) = ?
            """,
            (today_utc,),
        ).fetchone()
        return int(row["cnt"]) if row else 0

    def update_application(
        self,
        app_id: int,
        *,
        status: ApplicationStatus,
        resume_path: str | None = None,
        answers_json: str | None = None,
        pending_question: str | None = None,
        screenshot_path: str | None = None,
        error: str | None = None,
    ) -> bool:
        """Update status and artifact/error metadata for an `applications` row."""
        if status not in VALID_APPLICATION_STATUSES:
            raise ValueError(f"Invalid application status: {status}")

        now_iso = _utc_now().isoformat()
        cursor = self.conn.execute(
            """
            UPDATE applications
            SET status = ?,
                resume_path = COALESCE(?, resume_path),
                answers_json = COALESCE(?, answers_json),
                pending_question = ?,
                screenshot_path = COALESCE(?, screenshot_path),
                error = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                status,
                resume_path,
                answers_json,
                pending_question,
                screenshot_path,
                error,
                now_iso,
                app_id,
            ),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def get_feedback_examples(self, limit: int = 5) -> dict[str, list[dict[str, Any]]]:
        """Return recent positive (`saved`/`applied`) and negative (`hidden`) job examples."""
        def _fetch(statuses: tuple[str, ...]) -> list[dict[str, Any]]:
            placeholders = ",".join("?" for _ in statuses)
            rows = self.conn.execute(
                f"""
                SELECT company, title, location, source, extracted_json
                FROM seen_jobs
                WHERE status = 'extracted' AND user_status IN ({placeholders})
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (*statuses, limit),
            ).fetchall()
            items: list[dict[str, Any]] = []
            for row in rows:
                score = None
                if row["extracted_json"]:
                    try:
                        score = json.loads(row["extracted_json"]).get("fit_score")
                    except (TypeError, ValueError):
                        score = None
                items.append(
                    {
                        "company": row["company"],
                        "title": row["title"],
                        "location": row["location"],
                        "source": row["source"],
                        "fit_score": score,
                    }
                )
            return items

        return {
            "positive": _fetch(("saved", "applied")),
            "negative": _fetch(("hidden",)),
        }

    def get_source_quality_stats(self, top_domains: int = 8) -> dict[str, Any]:
        """Compute per-source extracted signal/noise ratios and lowest-scoring SearXNG domains."""
        rows = self.conn.execute(
            """
            SELECT source, canonical_url, extracted_json
            FROM seen_jobs
            WHERE status = 'extracted'
            """
        ).fetchall()

        by_source: dict[str, dict[str, Any]] = {}
        domain_stats: dict[str, dict[str, int]] = {}
        for row in rows:
            src = str(row["source"])
            score: int | None = None
            if row["extracted_json"]:
                try:
                    raw_score = json.loads(row["extracted_json"]).get("fit_score")
                    score = int(raw_score) if raw_score is not None else None
                except (TypeError, ValueError):
                    score = None

            bucket = by_source.setdefault(
                src, {"extracted": 0, "high": 0, "low": 0, "hit_rate_pct": 0.0}
            )
            bucket["extracted"] += 1
            if score is not None and score >= 7:
                bucket["high"] += 1
            elif score is not None and score <= 3:
                bucket["low"] += 1

            if src == "searxng":
                host = (urlparse(str(row["canonical_url"])).hostname or "").lower()
                if host:
                    d_bucket = domain_stats.setdefault(host, {"total": 0, "high": 0, "low": 0})
                    d_bucket["total"] += 1
                    if score is not None and score >= 7:
                        d_bucket["high"] += 1
                    elif score is not None and score <= 3:
                        d_bucket["low"] += 1

        for bucket in by_source.values():
            total = bucket["extracted"]
            bucket["hit_rate_pct"] = round((bucket["high"] / total) * 100.0, 1) if total else 0.0

        noisy_domains = sorted(
            (
                {"domain": host, **vals}
                for host, vals in domain_stats.items()
                if vals["low"] > 0
            ),
            key=lambda item: (item["low"], item["total"], -item["high"]),
            reverse=True,
        )[:top_domains]

        return {
            "by_source": dict(sorted(by_source.items())),
            "noisy_searxng_domains": noisy_domains,
        }
