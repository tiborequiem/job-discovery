"""Unit tests for the standalone local web viewer (`src/web.py`)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from src.apply.profile import load_answers_bank
from src.db import Database, compute_dedup_hash
from src.models import JobPosting, RawJob, RunStats
from src.web import ApplyRunner, PipelineRunner, create_app_server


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
        assert data["jobs"][0]["raw_description"] == "Build Python APIs."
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

        status, applied_upd = _http_json(
            f"{base}/api/jobs/status",
            method="POST",
            payload={
                "canonical_url": job.canonical_url,
                "user_status": "applied",
                "application_stage": "assessment",
                "notes": "Submitted resume",
            },
        )
        assert status == 200
        assert applied_upd["user_status"] == "applied"

        status, meta_upd = _http_json(
            f"{base}/api/jobs/meta",
            method="POST",
            payload={
                "canonical_url": job.canonical_url,
                "application_stage": "interview",
                "notes": "Technical round on Thu",
            },
        )
        assert status == 200
        assert meta_upd["application_stage"] == "interview"
        assert meta_upd["notes"] == "Technical round on Thu"
        assert meta_upd["applied_at"] is not None

        status, applied_data = _http_json(f"{base}/api/jobs?user_status=applied")
        assert status == 200
        assert applied_data["jobs"][0]["application_stage"] == "interview"
        assert applied_data["jobs"][0]["notes"] == "Technical round on Thu"

        status, bad_meta = _http_json(
            f"{base}/api/jobs/meta",
            method="POST",
            payload={"canonical_url": job.canonical_url, "application_stage": "bogus"},
        )
        assert status == 400

        status, missing_meta = _http_json(
            f"{base}/api/jobs/meta",
            method="POST",
            payload={"canonical_url": "https://parlex.ai/missing", "notes": "hello"},
        )
        assert status == 404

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


def test_web_apply_queue_resolver_screenshot_and_runner(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db_file = tmp_path / "jobs.db"
    artifacts_dir = tmp_path / "artifacts"
    answers_file = tmp_path / "answers_bank.yaml"
    answers_file.write_text("rules: []\n", encoding="utf-8")

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"""
apply:
  enabled: true
  min_fit_score: 8
  allowed_ats: ["greenhouse", "lever"]
  max_applies_per_day: 5
  answers_path: "{answers_file}"
  artifacts_dir: "{artifacts_dir}"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("DB_PATH", str(db_file))

    gh_job = RawJob(
        canonical_url="https://boards.greenhouse.io/acme/jobs/100",
        dedup_hash=compute_dedup_hash("Acme", "Backend Intern", "Remote"),
        source="greenhouse",
        company="Acme",
        title="Backend Intern",
        location="Remote",
        description_text="Python",
    )
    gh_post = JobPosting(
        canonical_url=gh_job.canonical_url,
        company="Acme",
        title="Backend Intern",
        location="Remote",
        remote_policy="remote",
        fit_score=9,
        skills=["Python"],
        summary="Backend role",
    )

    li_job = RawJob(
        canonical_url="https://www.linkedin.com/jobs/view/999",
        dedup_hash=compute_dedup_hash("BlockedCo", "Intern", "Remote"),
        source="searxng",
        company="BlockedCo",
        title="Intern",
        location="Remote",
        description_text="Blocked",
    )
    li_post = JobPosting(
        canonical_url=li_job.canonical_url,
        company="BlockedCo",
        title="Intern",
        location="Remote",
        remote_policy="remote",
        fit_score=9,
        skills=["Python"],
        summary="Blocked",
    )

    with Database(db_file) as db:
        for raw, post in [(gh_job, gh_post), (li_job, li_post)]:
            db.record_job(raw, status="discovered")
            db.mark_status(raw.canonical_url, "extracted", posting=post)

    class StubApplyRunner(ApplyRunner):
        def __init__(self) -> None:
            super().__init__()
            self._busy = False

        def start(
            self,
            config_path: Path,  # noqa: ARG002
            *,
            live: bool = False,
            url: str | None = None,
            limit: int | None = None,
        ) -> bool:
            if self._busy:
                return False
            self._busy = True
            self._live = live
            self._url = url
            self._limit = limit
            self._logs.append("Stub apply started")
            return True

        def snapshot(self) -> dict:
            return {
                "running": self._busy,
                "live": self._live,
                "url": self._url,
                "limit": self._limit,
                "started_at": "2026-12-18T18:00:00+00:00",
                "finished_at": None,
                "exit_code": None,
                "logs": list(self._logs),
            }

    server = create_app_server(
        port=0,
        config_path=cfg,
        apply_runner=StubApplyRunner(),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    try:
        # 1) Enqueue blocked domain -> 400
        st, bad_enq = _http_json(
            f"{base}/api/applications/enqueue",
            method="POST",
            payload={"canonical_url": li_job.canonical_url},
        )
        assert st == 400
        assert "Unsupported" in bad_enq["error"]

        # 2) Enqueue valid Greenhouse job -> 200
        st, ok_enq = _http_json(
            f"{base}/api/applications/enqueue",
            method="POST",
            payload={"canonical_url": gh_job.canonical_url},
        )
        assert st == 200
        assert ok_enq["enqueued"] is True
        assert ok_enq["ats_type"] == "greenhouse"

        # 3) GET /api/applications lists it with daily_cap
        st, apps_data = _http_json(f"{base}/api/applications")
        assert st == 200
        assert apps_data["counts"]["queued"] == 1
        assert apps_data["daily_cap"] == {"used": 0, "limit": 5}
        app_id = apps_data["applications"][0]["id"]

        # Simulate needs_human with a valid screenshot inside artifacts_dir
        app_art_dir = artifacts_dir / str(app_id)
        app_art_dir.mkdir(parents=True, exist_ok=True)
        png_bytes = b"\x89PNG\r\n\x1a\nfake-png"
        shot_file = app_art_dir / "pre_submit.png"
        shot_file.write_bytes(png_bytes)

        with Database(db_file) as db:
            db.update_application(
                app_id,
                status="needs_human",
                pending_question="Expected graduation year?",
                screenshot_path=str(shot_file),
                answers_json=json.dumps({"standard_fields": {"first_name": "Ada"}}),
            )

        # 4) Screenshot endpoint serves valid PNG
        with urllib.request.urlopen(f"{base}/api/applications/{app_id}/screenshot?kind=pre", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/png"
            assert resp.read() == png_bytes

        # 5) Screenshot endpoint rejects out-of-bounds path with 403
        outside_file = tmp_path / "secret.png"
        outside_file.write_bytes(b"secret")
        with Database(db_file) as db:
            db.conn.execute(
                "UPDATE applications SET screenshot_path = ? WHERE id = ?",
                (str(outside_file), app_id),
            )
            db.conn.commit()
        st, err_shot = _http_json(f"{base}/api/applications/{app_id}/screenshot")
        assert st == 403
        assert "outside" in err_shot["error"]

        # 6) Resolve endpoint saves answer to answers_bank.yaml and requeues
        st, res_data = _http_json(
            f"{base}/api/applications/{app_id}/resolve",
            method="POST",
            payload={
                "answer": "2026",
                "save_to_bank": True,
                "pattern": "graduation year",
                "answer_type": "text",
                "requeue": True,
            },
        )
        assert st == 200
        assert res_data["application"]["status"] == "queued"
        assert res_data["application"]["pending_question"] is None
        bank = load_answers_bank(answers_file)
        assert any(r.answer == "2026" and "graduation year" in r.patterns for r in bank.rules)

        # 7) Skip endpoint
        st, skip_data = _http_json(
            f"{base}/api/applications/{app_id}/skip",
            method="POST",
            payload={"reason": "Not ready"},
        )
        assert st == 200
        assert skip_data["status"] == "skipped"

        # 8) Single-flight POST /api/apply/run (202 then 409) + GET /api/apply/status
        st, run1 = _http_json(
            f"{base}/api/apply/run",
            method="POST",
            payload={"live": False, "limit": 1},
        )
        assert st == 202
        assert run1["started"] is True

        st, run2 = _http_json(
            f"{base}/api/apply/run",
            method="POST",
            payload={"live": True},
        )
        assert st == 409

        st, apply_status = _http_json(f"{base}/api/apply/status")
        assert st == 200
        assert apply_status["running"] is True
        assert "Stub apply started" in apply_status["logs"]
    finally:
        server.shutdown()
        server.server_close()
