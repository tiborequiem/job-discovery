"""Unit tests for the standalone local web viewer (`src/web.py`)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from src.db import Database, compute_dedup_hash
from src.models import JobPosting, RawJob, RunStats
from src.web import PipelineRunner, create_app_server


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_web_viewer_serves_html_filters_jobs_and_updates_status(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text("target_roles: []\n", encoding="utf-8")
    db_file = tmp_path / "jobs.db"
    monkeypatch.setenv("DB_PATH", str(db_file))

    job = RawJob(
        canonical_url="https://parlex.ai/careers/intern-backend",
        dedup_hash=compute_dedup_hash("parlex", "Backend Intern", "Cairo"),
        source="searxng",
        company="parlex",
        title="Backend Intern",
        location="Cairo",
        description_text="Build Python APIs.",
        posted_at=datetime.now(UTC),
    )
    posting = JobPosting(
        canonical_url=job.canonical_url,
        company="parlex",
        title="Backend Intern",
        location="Cairo",
        remote_policy="hybrid",
        fit_score=9,
        skills=["Python", "SQL"],
        match_reasons=["Cairo based"],
        summary="Backend internship at Parlex.",
    )

    old_job = RawJob(
        canonical_url="https://parlex.ai/careers/intern-old",
        dedup_hash=compute_dedup_hash("parlex", "Old Intern", "Cairo"),
        source="searxng",
        company="parlex",
        title="Old Intern",
        location="Cairo",
        description_text="Earlier run.",
        posted_at=datetime.now(UTC),
    )
    old_posting = JobPosting(
        canonical_url=old_job.canonical_url,
        company="parlex",
        title="Old Intern",
        location="Cairo",
        remote_policy="hybrid",
        fit_score=7,
        skills=["Python"],
        match_reasons=["Cairo based"],
        summary="Earlier run internship.",
    )

    with Database(db_file) as db:
        run1 = db.start_run()
        db.record_job(old_job, status="discovered")
        db.mark_status(old_job.canonical_url, "extracted", posting=old_posting)
        db.finish_run(RunStats(run_id=run1, discovered_count=1, extracted_count=1))

        run2 = db.start_run()
        db.record_job(job, status="discovered")
        db.mark_status(job.canonical_url, "extracted", posting=posting)
        db.finish_run(RunStats(run_id=run2, discovered_count=1, extracted_count=1))

    class StubRunner(PipelineRunner):
        def __init__(self) -> None:
            super().__init__()
            self._busy = False

        def start(self, config_path: Path, *, dry_run: bool = False) -> bool:
            if self._busy:
                return False
            self._busy = True
            self._dry_run = dry_run
            self._logs.append("Stub run started")
            return True

        def snapshot(self) -> dict:
            return {
                "running": self._busy,
                "dry_run": self._dry_run,
                "started_at": "2026-12-16T22:00:00+00:00",
                "finished_at": None,
                "exit_code": None,
                "logs": list(self._logs),
            }

    server = create_app_server(port=0, config_path=cfg, runner=StubRunner())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "Job Discovery" in html

        status, data = _http_json(f"{base}/api/jobs?min_score=8&q=Python")
        assert status == 200
        assert len(data["jobs"]) == 1
        assert data["jobs"][0]["company"] == "parlex"
        assert data["jobs"][0]["is_current_run"] is True
        assert data["current_run"]["count"] == 1

        status, current_only = _http_json(f"{base}/api/jobs?user_status=current_run")
        assert status == 200
        assert [j["title"] for j in current_only["jobs"]] == ["Backend Intern"]

        status, upd = _http_json(
            f"{base}/api/jobs/status",
            method="POST",
            payload={"canonical_url": job.canonical_url, "user_status": "saved"},
        )
        assert status == 200
        assert upd["user_status"] == "saved"

        status, saved_data = _http_json(f"{base}/api/jobs?user_status=saved")
        assert status == 200
        assert len(saved_data["jobs"]) == 1

        status, bad = _http_json(
            f"{base}/api/jobs/status",
            method="POST",
            payload={"canonical_url": job.canonical_url, "user_status": "invalid"},
        )
        assert status == 400
        assert "error" in bad

        status, run_res = _http_json(
            f"{base}/api/run",
            method="POST",
            payload={"dry_run": True},
        )
        assert status == 202
        assert run_res["started"] is True

        status, conflict = _http_json(
            f"{base}/api/run",
            method="POST",
            payload={"dry_run": False},
        )
        assert status == 409

        status, run_status = _http_json(f"{base}/api/run/status")
        assert status == 200
        assert run_status["running"] is True
        assert "Stub run started" in run_status["logs"]
    finally:
        server.shutdown()
        server.server_close()
