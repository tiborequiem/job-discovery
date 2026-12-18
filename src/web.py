"""Separate local web viewer for browsing, filtering, and triaging discovered jobs."""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
import threading
import webbrowser
from collections import deque
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from src.apply.base import detect_ats_type
from src.apply.profile import append_answer_rule
from src.config import load_settings
from src.db import VALID_APPLICATION_STAGES, Database

logger = logging.getLogger(__name__)

STATIC_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"
VALID_USER_STATUSES = frozenset({"inbox", "saved", "applied", "hidden"})
VALID_ANSWER_TYPES = frozenset({"text", "boolean", "select"})
SCREENSHOT_KINDS = {
    "pre": "pre_submit.png",
    "post": "post_submit.png",
    "error": "error_state.png",
}
_APP_SCREENSHOT_RE = re.compile(r"^/api/applications/(\d+)/screenshot$")
_APP_RESOLVE_RE = re.compile(r"^/api/applications/(\d+)/resolve$")
_APP_SKIP_RE = re.compile(r"^/api/applications/(\d+)/skip$")
MAX_BODY_BYTES = 64 * 1024


class PipelineRunner:
    """Thread-safe single-flight runner for `python -m src.cli run`."""

    def __init__(self, project_root: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._project_root = project_root or Path(__file__).resolve().parent.parent
        self._running = False
        self._dry_run = False
        self._started_at: str | None = None
        self._finished_at: str | None = None
        self._exit_code: int | None = None
        self._logs: deque[str] = deque(maxlen=500)

    def start(self, config_path: Path, *, dry_run: bool = False) -> bool:
        """Start a background CLI run if idle. Returns False when already running."""
        with self._lock:
            if self._running:
                return False
            self._running = True
            self._dry_run = dry_run
            self._started_at = datetime.now(UTC).isoformat()
            self._finished_at = None
            self._exit_code = None
            self._logs.clear()
            mode = "dry-run" if dry_run else "live run"
            self._logs.append(f"[{self._started_at}] Starting pipeline ({mode})...")

        thread = threading.Thread(
            target=self._execute,
            args=(config_path, dry_run),
            daemon=True,
        )
        thread.start()
        return True

    def _execute(self, config_path: Path, dry_run: bool) -> None:
        cmd = [sys.executable, "-u", "-m", "src.cli", "run", "--config", str(config_path)]
        if dry_run:
            cmd.append("--dry-run")

        exit_code = 1
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self._project_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                if line:
                    with self._lock:
                        self._logs.append(line)
            exit_code = proc.wait()
        except Exception as exc:
            with self._lock:
                self._logs.append(f"ERROR: Failed to launch CLI run: {exc}")
        finally:
            finished_at = datetime.now(UTC).isoformat()
            with self._lock:
                self._running = False
                self._finished_at = finished_at
                self._exit_code = exit_code
                self._logs.append(f"[{finished_at}] Finished with exit code {exit_code}.")

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe copy of the current run state and logs."""
        with self._lock:
            return {
                "running": self._running,
                "dry_run": self._dry_run,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "exit_code": self._exit_code,
                "logs": list(self._logs),
            }


class ApplyRunner:
    """Thread-safe single-flight runner for `python -m src.cli apply`."""

    def __init__(self, project_root: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._project_root = project_root or Path(__file__).resolve().parent.parent
        self._running = False
        self._live = False
        self._url: str | None = None
        self._limit: int | None = None
        self._started_at: str | None = None
        self._finished_at: str | None = None
        self._exit_code: int | None = None
        self._logs: deque[str] = deque(maxlen=500)

    def start(
        self,
        config_path: Path,
        *,
        live: bool = False,
        url: str | None = None,
        limit: int | None = None,
    ) -> bool:
        """Start a background CLI apply run if idle. Returns False when already running."""
        with self._lock:
            if self._running:
                return False
            self._running = True
            self._live = live
            self._url = url
            self._limit = limit
            self._started_at = datetime.now(UTC).isoformat()
            self._finished_at = None
            self._exit_code = None
            self._logs.clear()
            mode = "live" if live else "dry-run"
            self._logs.append(f"[{self._started_at}] Starting apply runner ({mode})...")

        thread = threading.Thread(
            target=self._execute,
            args=(config_path, live, url, limit),
            daemon=True,
        )
        thread.start()
        return True

    def _execute(
        self,
        config_path: Path,
        live: bool,
        url: str | None,
        limit: int | None,
    ) -> None:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "src.cli",
            "apply",
            "--config",
            str(config_path),
            "--live" if live else "--dry-run",
        ]
        if url:
            cmd.extend(["--url", url])
        if limit is not None:
            cmd.extend(["--limit", str(limit)])

        exit_code = 1
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self._project_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                if line:
                    with self._lock:
                        self._logs.append(line)
            exit_code = proc.wait()
        except Exception as exc:
            with self._lock:
                self._logs.append(f"ERROR: Failed to launch CLI apply run: {exc}")
        finally:
            finished_at = datetime.now(UTC).isoformat()
            with self._lock:
                self._running = False
                self._finished_at = finished_at
                self._exit_code = exit_code
                self._logs.append(f"[{finished_at}] Finished with exit code {exit_code}.")

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe copy of the current apply run state and logs."""
        with self._lock:
            return {
                "running": self._running,
                "live": self._live,
                "url": self._url,
                "limit": self._limit,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "exit_code": self._exit_code,
                "logs": list(self._logs),
            }


class _ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def create_app_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    config_path: Path = Path("config.yaml"),
    runner: PipelineRunner | None = None,
    apply_runner: ApplyRunner | None = None,
    html_path: Path = STATIC_HTML_PATH,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` for the local job viewer."""
    active_runner = runner or PipelineRunner()
    active_apply_runner = apply_runner or ApplyRunner()
    resolved_config = config_path

    class ViewerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            logger.debug("web %s - %s", self.address_string(), format % args)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_png(self, path: Path) -> None:
            body = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, path: Path) -> None:
            if not path.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI HTML asset not found"})
                return
            body = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length_raw = self.headers.get("Content-Length", "0")
            try:
                length = int(length_raw)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header") from exc
            if length < 0 or length > MAX_BODY_BYTES:
                raise ValueError("Request body size out of bounds")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("Expected JSON object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                self._send_html(html_path)
                return

            if parsed.path == "/api/jobs":
                params = parse_qs(parsed.query, keep_blank_values=True)
                q = params.get("q", [""])[0]
                source = params.get("source", [""])[0]
                remote_policy = params.get("remote_policy", [""])[0]
                user_status = params.get("user_status", ["active"])[0] or "active"
                date_filter = params.get("date", [""])[0]
                try:
                    min_score = max(1, min(10, int(params.get("min_score", ["1"])[0] or "1")))
                except ValueError:
                    min_score = 1

                env, _ = load_settings(config_path=resolved_config)
                with Database(env.db_path) as db:
                    data = db.query_extracted_jobs(
                        search=q,
                        min_score=min_score,
                        source=source,
                        remote_policy=remote_policy,
                        user_status=user_status,
                        date_filter=date_filter,
                    )
                    stats = db.get_stats()

                self._send_json(HTTPStatus.OK, {**data, "stats": stats})
                return

            if parsed.path == "/api/run/status":
                self._send_json(HTTPStatus.OK, active_runner.snapshot())
                return

            if parsed.path == "/api/apply/status":
                self._send_json(HTTPStatus.OK, active_apply_runner.snapshot())
                return

            if parsed.path == "/api/applications":
                params = parse_qs(parsed.query, keep_blank_values=True)
                status_filter = params.get("status", [""])[0] or None
                env, app_cfg = load_settings(config_path=resolved_config)
                artifacts_dir = app_cfg.apply.artifacts_dir
                with Database(env.db_path) as db:
                    data = db.list_applications(status=status_filter)
                    used_today = db.count_submitted_today()

                for item in data["applications"]:
                    app_dir = artifacts_dir / str(item["id"])
                    item["screenshots"] = [
                        kind
                        for kind, filename in SCREENSHOT_KINDS.items()
                        if (app_dir / filename).is_file()
                    ]

                self._send_json(
                    HTTPStatus.OK,
                    {
                        **data,
                        "daily_cap": {
                            "used": used_today,
                            "limit": app_cfg.apply.max_applies_per_day,
                        },
                    },
                )
                return

            screenshot_match = _APP_SCREENSHOT_RE.match(parsed.path)
            if screenshot_match:
                app_id = int(screenshot_match.group(1))
                params = parse_qs(parsed.query, keep_blank_values=True)
                kind = (params.get("kind", [""])[0] or "").strip().lower()
                if kind and kind not in SCREENSHOT_KINDS:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid screenshot kind"})
                    return

                env, app_cfg = load_settings(config_path=resolved_config)
                with Database(env.db_path) as db:
                    app_row = db.get_application(app_id)
                if app_row is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Application not found"})
                    return

                artifacts_root = app_cfg.apply.artifacts_dir.resolve()
                if kind:
                    candidate_path = (artifacts_root / str(app_id) / SCREENSHOT_KINDS[kind]).resolve()
                else:
                    raw_shot = app_row.get("screenshot_path")
                    if not raw_shot:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Screenshot not recorded"})
                        return
                    candidate_path = Path(raw_shot).resolve()

                if not candidate_path.is_relative_to(artifacts_root):
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"error": "Screenshot path outside artifacts directory"},
                    )
                    return
                if not candidate_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Screenshot file not found"})
                    return
                self._send_png(candidate_path)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if parsed.path == "/api/jobs/status":
                canonical_url = str(body.get("canonical_url") or "").strip()
                user_status = str(body.get("user_status") or "").strip()
                raw_stage = body.get("application_stage")
                application_stage = str(raw_stage).strip() if raw_stage is not None else None
                raw_notes = body.get("notes")
                notes = str(raw_notes) if raw_notes is not None else None
                if (
                    not canonical_url
                    or user_status not in VALID_USER_STATUSES
                    or (
                        application_stage is not None
                        and application_stage not in VALID_APPLICATION_STAGES
                    )
                ):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "canonical_url, valid user_status, and valid application_stage are required"},
                    )
                    return

                env, _ = load_settings(config_path=resolved_config)
                with Database(env.db_path) as db:
                    updated = db.set_user_status(
                        canonical_url,
                        user_status,  # type: ignore[arg-type]
                        application_stage=application_stage,
                        notes=notes,
                    )
                if not updated:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job URL not found"})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "canonical_url": canonical_url, "user_status": user_status},
                )
                return

            if parsed.path == "/api/jobs/meta":
                canonical_url = str(body.get("canonical_url") or "").strip()
                has_stage = "application_stage" in body and body.get("application_stage") is not None
                has_notes = "notes" in body and body.get("notes") is not None
                application_stage = str(body["application_stage"]).strip() if has_stage else None
                notes = str(body["notes"]) if has_notes else None

                if (
                    not canonical_url
                    or (not has_stage and not has_notes)
                    or (
                        application_stage is not None
                        and application_stage not in VALID_APPLICATION_STAGES
                    )
                ):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "canonical_url and valid application_stage or notes are required"},
                    )
                    return

                env, _ = load_settings(config_path=resolved_config)
                with Database(env.db_path) as db:
                    meta = db.set_job_meta(
                        canonical_url,
                        application_stage=application_stage,
                        notes=notes,
                    )
                if meta is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job URL not found"})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, **meta})
                return

            if parsed.path == "/api/run":
                dry_run = bool(body.get("dry_run", False))
                started = active_runner.start(resolved_config, dry_run=dry_run)
                if not started:
                    self._send_json(
                        HTTPStatus.CONFLICT,
                        {"error": "A pipeline run is already in progress"},
                    )
                    return
                self._send_json(HTTPStatus.ACCEPTED, {"started": True, "dry_run": dry_run})
                return

            if parsed.path == "/api/applications/enqueue":
                env, app_cfg = load_settings(config_path=resolved_config)
                apply_cfg = app_cfg.apply
                allowed_ats = {item.strip().lower() for item in apply_cfg.allowed_ats}

                if bool(body.get("auto", False)):
                    enqueued = 0
                    skipped = 0
                    with Database(env.db_path) as db:
                        candidates = db.get_apply_candidates(
                            min_fit_score=apply_cfg.min_fit_score,
                            require_no_red_flags=apply_cfg.require_no_red_flags,
                        )
                        for job in candidates:
                            ats_type = detect_ats_type(job["canonical_url"], source=job.get("source", ""))
                            if ats_type is None or ats_type not in allowed_ats:
                                skipped += 1
                                continue
                            added, _ = db.enqueue_application(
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
                    self._send_json(
                        HTTPStatus.OK,
                        {"ok": True, "enqueued": enqueued, "skipped": skipped},
                    )
                    return

                canonical_url = str(body.get("canonical_url") or "").strip()
                if not canonical_url:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "canonical_url or auto=true is required"},
                    )
                    return

                with Database(env.db_path) as db:
                    job = db.get_seen_job(canonical_url)
                    if job is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job URL not found"})
                        return
                    ats_type = detect_ats_type(job["canonical_url"], source=job.get("source", ""))
                    if ats_type is None or ats_type not in allowed_ats:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "Unsupported or blocked ATS URL for auto-apply"},
                        )
                        return
                    added, reason = db.enqueue_application(
                        canonical_url=job["canonical_url"],
                        company=job["company"],
                        apply_url=job["canonical_url"],
                        ats_type=ats_type,
                        company_cooldown_days=apply_cfg.company_cooldown_days,
                    )

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "enqueued": added,
                        "reason": reason,
                        "ats_type": ats_type,
                    },
                )
                return

            resolve_match = _APP_RESOLVE_RE.match(parsed.path)
            if resolve_match:
                app_id = int(resolve_match.group(1))
                env, app_cfg = load_settings(config_path=resolved_config)
                with Database(env.db_path) as db:
                    if db.get_application(app_id) is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Application not found"})
                        return
                    if bool(body.get("manual_applied", False)):
                        db.mark_application_submitted_manual(app_id)
                        self._send_json(
                            HTTPStatus.OK,
                            {"ok": True, "application": db.get_application(app_id)},
                        )
                        return

                answer = str(body.get("answer") or "").strip()
                save_to_bank = bool(body.get("save_to_bank", False))
                pattern = str(body.get("pattern") or "").strip()
                answer_type = str(body.get("answer_type") or "text").strip().lower()
                requeue = bool(body.get("requeue", True))

                if answer_type not in VALID_ANSWER_TYPES:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid answer_type"})
                    return

                saved_rule = None
                if save_to_bank and answer and pattern:
                    rule = append_answer_rule(
                        app_cfg.apply.answers_path,
                        pattern=pattern,
                        answer=answer,
                        answer_type=answer_type,  # type: ignore[arg-type]
                    )
                    saved_rule = rule.model_dump(mode="json")

                with Database(env.db_path) as db:
                    if requeue:
                        db.requeue_application(app_id)
                    updated_app = db.get_application(app_id)

                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "saved_rule": saved_rule, "application": updated_app},
                )
                return

            skip_match = _APP_SKIP_RE.match(parsed.path)
            if skip_match:
                app_id = int(skip_match.group(1))
                reason = body.get("reason")
                clean_reason = str(reason).strip() if reason is not None else "Skipped from UI"
                env, _ = load_settings(config_path=resolved_config)
                with Database(env.db_path) as db:
                    ok = db.skip_application(app_id, reason=clean_reason)
                if not ok:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Application not found"})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "id": app_id, "status": "skipped"},
                )
                return

            if parsed.path == "/api/apply/run":
                live = bool(body.get("live", False))
                raw_url = body.get("url")
                url = str(raw_url).strip() if raw_url else None
                raw_limit = body.get("limit")
                limit: int | None = None
                if raw_limit is not None:
                    try:
                        limit = int(raw_limit)
                    except (TypeError, ValueError):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid limit"})
                        return
                    if limit < 1:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "limit must be >= 1"})
                        return

                started = active_apply_runner.start(
                    resolved_config,
                    live=live,
                    url=url,
                    limit=limit,
                )
                if not started:
                    self._send_json(
                        HTTPStatus.CONFLICT,
                        {"error": "An apply run is already in progress"},
                    )
                    return
                self._send_json(
                    HTTPStatus.ACCEPTED,
                    {"started": True, "live": live, "url": url, "limit": limit},
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return _ReusableHTTPServer((host, port), ViewerHandler)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for launching the local job discovery web viewer."""
    parser = argparse.ArgumentParser(
        description="Run the local Job Discovery web viewer."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to config.yaml.",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the local viewer URL in your default browser.",
    )
    args = parser.parse_args(argv)

    server = create_app_server(
        host=args.host,
        port=args.port,
        config_path=args.config,
    )
    url = f"http://{args.host}:{server.server_port}"
    print(f"Job Discovery UI listening at {url} (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Job Discovery UI.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
