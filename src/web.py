"""Separate local web viewer for browsing, filtering, and triaging discovered jobs."""

from __future__ import annotations

import argparse
import json
import logging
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

from src.config import load_settings
from src.db import Database

logger = logging.getLogger(__name__)

STATIC_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"
VALID_USER_STATUSES = frozenset({"inbox", "saved", "applied", "hidden"})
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


class _ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def create_app_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    config_path: Path = Path("config.yaml"),
    runner: PipelineRunner | None = None,
    html_path: Path = STATIC_HTML_PATH,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` for the local job viewer."""
    active_runner = runner or PipelineRunner()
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
                if not canonical_url or user_status not in VALID_USER_STATUSES:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "canonical_url and valid user_status are required"},
                    )
                    return

                env, _ = load_settings(config_path=resolved_config)
                with Database(env.db_path) as db:
                    updated = db.set_user_status(canonical_url, user_status)  # type: ignore[arg-type]
                if not updated:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job URL not found"})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "canonical_url": canonical_url, "user_status": user_status},
                )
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
