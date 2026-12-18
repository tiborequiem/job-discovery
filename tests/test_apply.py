"""Unit tests for Phase 6A auto-apply foundation and dry-run Greenhouse adapter."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from src.apply.ashby import AshbyAdapter
from src.apply.base import ApplyOutcome, detect_ats_type, finalize_application, get_adapter
from src.apply.browser import (
    detect_captcha_or_verification,
    enforce_min_dwell,
    human_type,
    is_interactable,
)
from src.apply.generic import GenericPortalAdapter
from src.apply.greenhouse import GreenhouseAdapter
from src.apply.lever import LeverAdapter
from src.apply.mapper import FormField, map_fields
from src.apply.notify import notify_application_event
from src.apply.profile import append_answer_rule, load_answers_bank, load_candidate_profile
from src.apply.tailor import tailor_resume_for_job
from src.apply.workable import WorkableAdapter
from src.cli import app
from src.config import AppConfig, ApplyConfig, EnvSettings, NotificationsConfig
from src.db import Database, compute_dedup_hash
from src.models import JobPosting, RawJob


class _FakeLocator:
    def __init__(
        self,
        *,
        visible: bool = True,
        enabled: bool = True,
        attrs: dict[str, str | None] | None = None,
        box: dict[str, float] | None = None,
    ) -> None:
        self._visible = visible
        self._enabled = enabled
        self._attrs = attrs or {}
        self._box = box if box is not None else {"x": 10, "y": 20, "width": 200, "height": 32}
        self.typed: list[str] = []
        self.filled: list[str] = []
        self.clicked = False

    def is_visible(self) -> bool:
        return self._visible

    def is_enabled(self) -> bool:
        return self._enabled

    def get_attribute(self, name: str) -> str | None:
        return self._attrs.get(name)

    def bounding_box(self) -> dict[str, float] | None:
        return self._box

    def scroll_into_view_if_needed(self) -> None:
        return None

    def click(self) -> None:
        self.clicked = True

    def fill(self, value: str) -> None:
        self.filled.append(value)

    def press_sequentially(self, ch: str, delay: int = 0) -> None:
        self.typed.append(ch)


def test_load_candidate_profile_and_answers_bank_examples(tmp_path: Path) -> None:
    profile = load_candidate_profile(Path("candidate/profile.example.yaml"))
    assert profile.first_name == "Ada"
    assert profile.email == "ada@example.com"
    assert profile.work_authorization["Egypt"]

    bank = load_answers_bank(Path("candidate/answers_bank.example.yaml"))
    assert len(bank.rules) >= 4
    assert bank.rules[0].id == "work_auth_us"

    with pytest.raises(FileNotFoundError):
        load_candidate_profile(tmp_path / "missing_profile.yaml")
    with pytest.raises(FileNotFoundError):
        load_answers_bank(tmp_path / "missing_bank.yaml")

    bad_profile = tmp_path / "bad_profile.yaml"
    bad_profile.write_text("first_name: ''\nlast_name: Doe\nemail: not-an-email\nphone: '123'\nresume_path: r.pdf\n")
    with pytest.raises(ValueError):
        load_candidate_profile(bad_profile)


def test_applications_table_dedup_cooldown_and_daily_cap(tmp_path: Path) -> None:
    db_file = tmp_path / "apply.db"
    with Database(db_file) as db:
        added, reason = db.enqueue_application(
            "https://boards.greenhouse.io/acme/jobs/1?utm_source=x",
            "Acme Corp",
            "https://boards.greenhouse.io/acme/jobs/1",
            "greenhouse",
            company_cooldown_days=14,
        )
        assert added is True
        assert reason == "queued"

        dup, dup_reason = db.enqueue_application(
            "https://boards.greenhouse.io/acme/jobs/1/",
            "Acme Corp",
            "https://boards.greenhouse.io/acme/jobs/1/",
            "greenhouse",
        )
        assert dup is False
        assert "already_in_queue" in dup_reason

        queued = db.get_queued_applications(limit=5)
        assert len(queued) == 1
        app_id = queued[0]["id"]

        db.update_application(
            app_id,
            status="submitted",
            resume_path="candidate/resumes/resume.pdf",
            answers_json='{"ok": true}',
        )
        assert db.count_submitted_today() == 1

        # Second role at same company blocked by 14-day cooldown
        cool_added, cool_reason = db.enqueue_application(
            "https://boards.greenhouse.io/acme/jobs/2",
            "  acme   corp ",
            "https://boards.greenhouse.io/acme/jobs/2",
            "greenhouse",
            company_cooldown_days=14,
        )
        assert cool_added is False
        assert "company_cooldown" in cool_reason

        # Backdate previous submission beyond cooldown window -> allowed
        old_ts = (datetime.now(UTC) - timedelta(days=20)).isoformat()
        db.conn.execute("UPDATE applications SET updated_at = ? WHERE id = ?", (old_ts, app_id))
        db.conn.commit()
        assert db.count_submitted_today() == 0

        after_cool, _ = db.enqueue_application(
            "https://boards.greenhouse.io/acme/jobs/2",
            "Acme Corp",
            "https://boards.greenhouse.io/acme/jobs/2",
            "greenhouse",
            company_cooldown_days=14,
        )
        assert after_cool is True


def test_honeypot_visibility_guard_and_human_type_and_captcha() -> None:
    assert is_interactable(_FakeLocator()) is True
    assert is_interactable(_FakeLocator(visible=False)) is False
    assert is_interactable(_FakeLocator(enabled=False)) is False
    assert is_interactable(_FakeLocator(attrs={"aria-hidden": "true"})) is False
    assert is_interactable(_FakeLocator(attrs={"tabindex": "-1"})) is False
    assert is_interactable(_FakeLocator(attrs={"disabled": ""})) is False
    assert is_interactable(_FakeLocator(box={"x": 0, "y": 0, "width": 1, "height": 20})) is False
    assert is_interactable(_FakeLocator(box={"x": -5, "y": 10, "width": 100, "height": 20})) is False

    honeypot = _FakeLocator(attrs={"aria-hidden": "true"})
    with pytest.raises(ValueError, match="Refusing to interact"):
        human_type(honeypot, "trap")

    short_loc = _FakeLocator()
    human_type(short_loc, "Ada")
    assert short_loc.clicked is True
    assert "".join(short_loc.typed) == "Ada"

    long_loc = _FakeLocator()
    long_url = "https://www.linkedin.com/in/ada-lovelace-engineer"
    human_type(long_loc, long_url, sleep_fn=lambda _s: None)
    assert long_loc.filled[-1] == long_url

    slept: list[float] = []
    enforce_min_dwell(100.0, 15.0, monotonic_fn=lambda: 105.0, sleep_fn=slept.append)
    assert len(slept) == 1 and slept[0] >= 10.0

    fake_turnstile_page = SimpleNamespace(
        frames=[SimpleNamespace(url="https://challenges.cloudflare.com/turnstile/v0", name="")],
        locator=lambda _sel: SimpleNamespace(count=lambda: 0, inner_text=lambda timeout=0: ""),
    )
    assert "Turnstile" in (detect_captcha_or_verification(fake_turnstile_page) or "")


def test_mapper_deterministic_llm_escalation_and_malformed_fallback() -> None:
    profile = load_candidate_profile(Path("candidate/profile.example.yaml"))
    bank = load_answers_bank(Path("candidate/answers_bank.example.yaml"))

    fields = [
        FormField(
            field_id="#q_auth",
            label="Are you legally authorized to work in the United States?",
            input_type="select",
            required=True,
            options=["Yes", "No"],
        ),
        FormField(
            field_id="#q_uni",
            label="University / School Name",
            input_type="text",
            required=False,
        ),
        FormField(
            field_id="#q_essay",
            label="Why do you want to work at Acme?",
            input_type="textarea",
            required=True,
        ),
        FormField(
            field_id="#q_gpa_custom",
            label="Cumulative Grade Point Average",
            input_type="text",
            required=False,
        ),
    ]

    class _FakeCompletions:
        def __init__(self, payload: str) -> None:
            self._payload = payload
            self.calls = 0

        def create(self, **_kwargs):
            self.calls += 1
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=self._payload))]
            )

    fake_completions = _FakeCompletions(
        """```json
        {
          "mappings": {
            "#q_essay": {"action": "NEEDS_HUMAN", "value": null, "reason": "Novel open-ended essay"},
            "#q_gpa_custom": {"action": "FILL", "value": "3.85/4.0", "reason": "From profile.gpa"}
          }
        }
        ```"""
    )
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions))
    fake_client.chat.completions = fake_completions

    results = map_fields(
        fields,
        profile,
        bank,
        env=EnvSettings(_env_file=None, llm_api_key="test", llm_model="gpt-4o-mini"),
        llm_client=fake_client,
    )
    assert fake_completions.calls == 1
    by_id = {r.field_id: r for r in results}
    assert by_id["#q_auth"].action == "FILL"
    assert by_id["#q_auth"].value == "No"
    assert by_id["#q_auth"].source == "answers_bank"
    assert by_id["#q_uni"].action == "FILL"
    assert by_id["#q_uni"].value == "Cairo University"
    assert by_id["#q_uni"].source == "profile"
    assert by_id["#q_essay"].action == "NEEDS_HUMAN"
    assert by_id["#q_gpa_custom"].action == "FILL"
    assert by_id["#q_gpa_custom"].value == "3.85/4.0"

    # Malformed LLM JSON safely escalates unmatched fields to NEEDS_HUMAN
    bad_client = SimpleNamespace(
        chat=SimpleNamespace(completions=_FakeCompletions("not valid json at all"))
    )
    fallback_results = map_fields(
        [fields[2]],
        profile,
        bank,
        env=EnvSettings(_env_file=None, llm_api_key="test", llm_model="gpt-4o-mini"),
        llm_client=bad_client,
    )
    assert fallback_results[0].action == "NEEDS_HUMAN"
    assert fallback_results[0].source == "escalated"


def test_cli_apply_queue_and_safety_lock(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "jobs.db"
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
apply:
  enabled: true
  min_fit_score: 8
  require_no_red_flags: true
  allowed_ats: ["greenhouse"]
  company_cooldown_days: 14
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("DB_PATH", str(db_file))

    eligible = RawJob(
        canonical_url="https://boards.greenhouse.io/acme/jobs/101",
        dedup_hash=compute_dedup_hash("Acme", "Backend Intern", "Remote"),
        source="greenhouse",
        company="Acme",
        title="Backend Intern",
        location="Remote",
        description_text="Python APIs",
    )
    eligible_post = JobPosting(
        canonical_url=eligible.canonical_url,
        company="Acme",
        title="Backend Intern",
        location="Remote",
        remote_policy="remote",
        fit_score=9,
        red_flags=[],
        skills=["Python"],
        summary="Great role",
    )

    flagged = RawJob(
        canonical_url="https://boards.greenhouse.io/beta/jobs/202",
        dedup_hash=compute_dedup_hash("Beta", "Backend Intern", "Remote"),
        source="greenhouse",
        company="Beta",
        title="Backend Intern",
        location="Remote",
        description_text="Senior only",
    )
    flagged_post = JobPosting(
        canonical_url=flagged.canonical_url,
        company="Beta",
        title="Backend Intern",
        location="Remote",
        remote_policy="remote",
        fit_score=9,
        red_flags=["Requires 5+ years experience"],
        skills=["Python"],
        summary="Too senior",
    )

    linkedin_job = RawJob(
        canonical_url="https://www.linkedin.com/jobs/view/303",
        dedup_hash=compute_dedup_hash("Gamma", "Backend Intern", "Remote"),
        source="searxng",
        company="Gamma",
        title="Backend Intern",
        location="Remote",
        description_text="LinkedIn URL",
    )
    linkedin_post = JobPosting(
        canonical_url=linkedin_job.canonical_url,
        company="Gamma",
        title="Backend Intern",
        location="Remote",
        remote_policy="remote",
        fit_score=10,
        red_flags=[],
        skills=["Python"],
        summary="Unsupported domain",
    )

    with Database(db_file) as db:
        for raw, post in [
            (eligible, eligible_post),
            (flagged, flagged_post),
            (linkedin_job, linkedin_post),
        ]:
            db.record_job(raw, status="discovered")
            db.mark_status(raw.canonical_url, "extracted", posting=post)
        db.set_user_status(eligible.canonical_url, "saved")

    runner = CliRunner()
    res = runner.invoke(app, ["apply-queue", "--config", str(cfg_file)])
    assert res.exit_code == 0, res.output
    assert "enqueued=1" in res.output
    assert "skipped=1" in res.output  # linkedin_job skipped; flagged filtered out by require_no_red_flags

    with Database(db_file) as db:
        queued = db.get_queued_applications(limit=10)
        assert len(queued) == 1
        assert queued[0]["canonical_url"] == eligible.canonical_url
        assert queued[0]["ats_type"] == "greenhouse"


def test_adapter_registry_and_normalize_urls() -> None:
    assert isinstance(get_adapter("greenhouse"), GreenhouseAdapter)
    assert isinstance(get_adapter("lever"), LeverAdapter)
    assert isinstance(get_adapter("ashby"), AshbyAdapter)
    assert isinstance(get_adapter("workable"), WorkableAdapter)
    with pytest.raises(ValueError, match="Unsupported ATS"):
        get_adapter("workday")

    assert (
        get_adapter("greenhouse").normalize_apply_url("https://boards.greenhouse.io/acme/jobs/123/?gh_src=x")
        == "https://boards.greenhouse.io/acme/jobs/123"
    )
    assert (
        get_adapter("lever").normalize_apply_url("https://jobs.lever.co/acme/uuid-1?lever-source=y")
        == "https://jobs.lever.co/acme/uuid-1/apply"
    )
    assert (
        get_adapter("lever").normalize_apply_url("https://jobs.lever.co/acme/uuid-1/apply")
        == "https://jobs.lever.co/acme/uuid-1/apply"
    )
    assert (
        get_adapter("ashby").normalize_apply_url("https://jobs.ashbyhq.com/acme/uuid-2/")
        == "https://jobs.ashbyhq.com/acme/uuid-2/application"
    )
    assert (
        get_adapter("ashby").normalize_apply_url("https://jobs.ashbyhq.com/acme/uuid-2/application")
        == "https://jobs.ashbyhq.com/acme/uuid-2/application"
    )
    assert (
        get_adapter("workable").normalize_apply_url("https://apply.workable.com/acme/j/ABCD1234/")
        == "https://apply.workable.com/acme/j/ABCD1234"
    )

    assert detect_ats_type("https://jobs.lever.co/acme/123") == "lever"
    assert detect_ats_type("https://jobs.ashbyhq.com/acme/123") == "ashby"
    assert detect_ats_type("https://apply.workable.com/acme/j/123") == "workable"
    assert detect_ats_type("https://www.linkedin.com/jobs/view/123", source="lever") is None
    assert detect_ats_type("https://www.indeed.com/viewjob?jk=1", source="greenhouse") is None


class _FakeGateSubmitLoc:
    def __init__(self, *, visible: bool = True, on_click=None) -> None:
        self._visible = visible
        self._on_click = on_click
        self.click_count = 0

    def count(self) -> int:
        return 1

    def is_visible(self) -> bool:
        return self._visible

    def is_enabled(self) -> bool:
        return True

    def get_attribute(self, _name: str) -> str | None:
        return None

    def bounding_box(self) -> dict[str, float]:
        return {"x": 20, "y": 40, "width": 140, "height": 36}

    def click(self) -> None:
        self.click_count += 1
        if self._on_click:
            self._on_click()


class _FakeGatePage:
    def __init__(
        self,
        *,
        submit_loc: _FakeGateSubmitLoc,
        body_text: str = "",
        captcha: bool = False,
        validation_errors: list[str] | None = None,
    ) -> None:
        self.url = "https://boards.greenhouse.io/acme/jobs/1"
        self.frames = (
            [SimpleNamespace(url="https://challenges.cloudflare.com/turnstile", name="")]
            if captcha
            else []
        )
        self._submit_loc = submit_loc
        self.body_text = body_text
        self.validation_errors = validation_errors or []
        self.screenshots: list[str] = []

    def screenshot(self, path: str, full_page: bool = True) -> None:  # noqa: ARG002
        Path(path).write_bytes(b"png")
        self.screenshots.append(Path(path).name)

    def locator(self, selector: str):
        page = self
        if "submit" in selector:
            return SimpleNamespace(first=self._submit_loc, count=lambda: 1)
        if selector == "body":
            return SimpleNamespace(
                count=lambda: 1,
                inner_text=lambda timeout=0: page.body_text,  # noqa: ARG005
            )
        if selector == ".error-message" and self.validation_errors:
            items = [
                SimpleNamespace(
                    is_visible=lambda: True,
                    inner_text=lambda timeout=0, msg=m: msg,  # noqa: ARG005
                )
                for m in self.validation_errors
            ]
            return SimpleNamespace(
                count=lambda: len(items),
                nth=lambda idx: items[idx],
                first=items[0],
            )
        return SimpleNamespace(
            count=lambda: 0,
            first=SimpleNamespace(count=lambda: 0, is_visible=lambda: False),
        )


def test_live_submission_gate_blocks_captcha_and_needs_human(tmp_path: Path) -> None:
    submit_btn = _FakeGateSubmitLoc()
    captcha_page = _FakeGatePage(submit_loc=submit_btn, captcha=True)
    out_captcha = finalize_application(
        captcha_page,
        artifact_dir=tmp_path / "cap",
        answers_record={"needs_human_required": []},
        start_monotonic=0.0,
        min_dwell_seconds=0.0,
        dry_run=False,
        submit_selectors=("button[type='submit']",),
        sleep_fn=lambda _s: None,
    )
    assert out_captcha.status == "needs_human"
    assert "Turnstile" in (out_captcha.pending_question or "")
    assert submit_btn.click_count == 0
    assert (tmp_path / "cap" / "pre_submit.png").exists()

    human_page = _FakeGatePage(submit_loc=submit_btn, captcha=False)
    out_human = finalize_application(
        human_page,
        artifact_dir=tmp_path / "hum",
        answers_record={"needs_human_required": ["Why do you want this role?"]},
        start_monotonic=0.0,
        min_dwell_seconds=0.0,
        dry_run=False,
        submit_selectors=("button[type='submit']",),
        sleep_fn=lambda _s: None,
    )
    assert out_human.status == "needs_human"
    assert "Why do you want this role?" in (out_human.pending_question or "")
    assert submit_btn.click_count == 0


def test_live_submission_validation_error_never_retries_submit(tmp_path: Path) -> None:
    submit_btn = _FakeGateSubmitLoc()
    err_page = _FakeGatePage(
        submit_loc=submit_btn,
        validation_errors=["Phone number is required"],
    )
    outcome = finalize_application(
        err_page,
        artifact_dir=tmp_path / "val",
        answers_record={"needs_human_required": []},
        start_monotonic=0.0,
        min_dwell_seconds=0.0,
        dry_run=False,
        submit_selectors=("button[type='submit']",),
        sleep_fn=lambda _s: None,
        confirm_timeout_seconds=0.1,
        confirm_poll_interval=0.05,
    )
    assert outcome.status == "needs_human"
    assert "Phone number is required" in (outcome.pending_question or "")
    assert submit_btn.click_count == 1
    assert "pre_submit.png" in err_page.screenshots
    assert "error_state.png" in err_page.screenshots


def test_live_submission_confirmed_and_cli_filters_and_daily_cap(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db_file = tmp_path / "jobs.db"
    cfg_file = tmp_path / "config.yaml"
    resume_file = tmp_path / "resume.pdf"
    resume_file.write_bytes(b"%PDF-1.4 test")
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(
        f"""
first_name: Ada
last_name: Lovelace
email: ada@example.com
phone: "+201000000000"
resume_path: "{resume_file}"
""",
        encoding="utf-8",
    )
    answers_file = tmp_path / "answers.yaml"
    answers_file.write_text("rules: []\n", encoding="utf-8")
    cfg_file.write_text(
        f"""
apply:
  enabled: true
  allowed_ats: ["greenhouse", "lever", "ashby", "workable"]
  max_applies_per_day: 2
  min_dwell_seconds: 0.0
  inter_apply_delay_range: [0.0, 0.0]
  profile_path: "{profile_file}"
  answers_path: "{answers_file}"
  browser_profile_dir: "{tmp_path / 'browser_profile'}"
  artifacts_dir: "{tmp_path / 'artifacts'}"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("DB_PATH", str(db_file))

    jobs = [
        (
            "https://jobs.lever.co/acme/role-1",
            "Acme",
            "lever",
        ),
        (
            "https://boards.greenhouse.io/beta/jobs/2",
            "Beta",
            "greenhouse",
        ),
        (
            "https://jobs.ashbyhq.com/gamma/role-3",
            "Gamma",
            "ashby",
        ),
    ]
    with Database(db_file) as db:
        for u, comp, ats_name in jobs:
            raw = RawJob(
                canonical_url=u,
                dedup_hash=compute_dedup_hash(comp, "Backend Intern", "Remote"),
                source=ats_name if ats_name != "ashby" else "ashby",
                company=comp,
                title="Backend Intern",
                location="Remote",
                description_text="Python APIs",
            )
            post = JobPosting(
                canonical_url=u,
                company=comp,
                title="Backend Intern",
                location="Remote",
                remote_policy="remote",
                fit_score=9,
                skills=["Python"],
                summary="Role",
            )
            db.record_job(raw, status="discovered")
            db.mark_status(u, "extracted", posting=post)
            db.enqueue_application(u, comp, u, ats_name)

    @contextmanager
    def _fake_context(*_args, **_kwargs):
        fake_page = SimpleNamespace(goto=lambda *_a, **_kw: None)
        yield SimpleNamespace(), fake_page

    class _FakeAdapter:
        def normalize_apply_url(self, u: str) -> str:
            return u

        def run(self, *_args, dry_run: bool, artifact_dir: Path, **_kwargs) -> ApplyOutcome:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            shot = artifact_dir / ("pre_submit.png" if dry_run else "post_submit.png")
            shot.write_bytes(b"png")
            return ApplyOutcome(
                status="dry_run_ready" if dry_run else "submitted",
                answers={"ok": True},
                screenshot_path=str(shot),
            )

    monkeypatch.setattr("src.cli.launch_apply_context", _fake_context)
    monkeypatch.setattr("src.cli.get_adapter", lambda _ats: _FakeAdapter())

    runner = CliRunner()
    # 1) Targeted --ats lever --live updates applications AND seen_jobs.user_status='applied'
    res1 = runner.invoke(app, ["apply", "--config", str(cfg_file), "--live", "--ats", "lever"])
    assert res1.exit_code == 0, res1.output
    assert "submitted=1" in res1.output

    with Database(db_file) as db:
        app_row = db.conn.execute(
            "SELECT status FROM applications WHERE canonical_url = ?",
            ("https://jobs.lever.co/acme/role-1",),
        ).fetchone()
        seen_row = db.conn.execute(
            "SELECT user_status, applied_at FROM seen_jobs WHERE canonical_url = ?",
            ("https://jobs.lever.co/acme/role-1",),
        ).fetchone()
        assert app_row["status"] == "submitted"
        assert seen_row["user_status"] == "applied"
        assert seen_row["applied_at"] is not None

    # 2) Targeted --url processes the Beta job and hits max_applies_per_day=2
    res2 = runner.invoke(
        app,
        ["apply", "--config", str(cfg_file), "--live", "--url", "https://boards.greenhouse.io/beta/jobs/2"],
    )
    assert res2.exit_code == 0, res2.output
    assert "submitted=1" in res2.output

    # 3) Third apply hits daily cap (2/2) and processes 0 remaining jobs (Gamma stays queued)
    res3 = runner.invoke(app, ["apply", "--config", str(cfg_file), "--live"])
    assert res3.exit_code == 0, res3.output
    assert "Daily auto-apply cap reached (2/2)" in res3.output

    with Database(db_file) as db:
        gamma_q = db.get_queued_applications(limit=5)
        assert [row["canonical_url"] for row in gamma_q] == ["https://jobs.ashbyhq.com/gamma/role-3"]


def test_append_answer_rule_atomic_utf8_and_dedup(tmp_path: Path) -> None:
    answers_file = tmp_path / "answers_bank.yaml"
    answers_file.write_text(
        """rules:
  - id: existing_rule
    patterns:
      - "work authorization"
    answer: "Yes"
    type: boolean
""",
        encoding="utf-8",
    )

    added = append_answer_rule(
        answers_file,
        pattern="Current city — Cairo / مصر",
        answer="Cairo, Egypt — القاهرة",
        answer_type="text",
    )
    assert added.answer == "Cairo, Egypt — القاهرة"

    # Duplicate (pattern, answer) should not append a second rule
    dup = append_answer_rule(
        answers_file,
        pattern="current city — cairo / مصر",
        answer="Cairo, Egypt — القاهرة",
        answer_type="text",
    )
    assert dup.id == added.id

    reloaded = load_answers_bank(answers_file)
    assert len(reloaded.rules) == 2
    assert reloaded.rules[0].id == "existing_rule"
    assert reloaded.rules[1].patterns == ["Current city — Cairo / مصر"]
    assert reloaded.rules[1].answer == "Cairo, Egypt — القاهرة"


def test_notify_application_event_telegram_desktop_and_isolation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    shot = tmp_path / "pre_submit.png"
    shot.write_bytes(b"png")

    env = EnvSettings(
        _env_file=None,
        notify_telegram_bot_token="bot123",
        notify_telegram_chat_id="chat456",
    )
    cfg = ApplyConfig(
        notifications=NotificationsConfig(
            desktop_enabled=True,
            telegram_enabled=True,
            ui_base_url="http://127.0.0.1:8765",
            notify_on=["needs_human", "submitted"],
        )
    )
    app_record = {
        "company": "Acme",
        "title": "Backend Intern",
        "apply_url": "https://boards.greenhouse.io/acme/jobs/1",
    }
    outcome = ApplyOutcome(
        status="needs_human",
        pending_question="Verify Cloudflare Turnstile",
        screenshot_path=str(shot),
    )

    posted_calls: list[dict] = []

    def _fake_post(url: str, **kwargs):
        posted_calls.append({"url": url, **kwargs})
        return SimpleNamespace(raise_for_status=lambda: None)

    popen_calls: list[list[str]] = []
    monkeypatch.setattr("src.apply.notify.httpx.post", _fake_post)
    monkeypatch.setattr("src.apply.notify.shutil.which", lambda _name: "/usr/bin/notify-send")
    monkeypatch.setattr(
        "src.apply.notify.subprocess.Popen",
        lambda cmd, **_kw: popen_calls.append(cmd),
    )

    sent = notify_application_event(app_record, outcome, env, cfg)
    assert sent is True
    assert len(posted_calls) == 1
    assert posted_calls[0]["url"].endswith("/botbot123/sendPhoto")
    assert "Acme" in posted_calls[0]["data"]["caption"]
    assert "Verify Cloudflare Turnstile" in posted_calls[0]["data"]["caption"]
    assert len(popen_calls) == 1
    assert popen_calls[0][:3] == ["/usr/bin/notify-send", "-u", "critical"]

    # Network failure must be isolated and never raise
    def _boom(*_a, **_kw):
        raise RuntimeError("network down")

    monkeypatch.setattr("src.apply.notify.httpx.post", _boom)
    monkeypatch.setattr("src.apply.notify.shutil.which", lambda _name: None)
    assert notify_application_event(app_record, outcome, env, cfg) is False


def test_tailor_resume_rejects_hallucinated_ids_and_falls_back(tmp_path: Path) -> None:
    fallback_pdf = tmp_path / "base_resume.pdf"
    fallback_pdf.write_bytes(b"%PDF-1.4 base")
    out_pdf = tmp_path / "tailored.pdf"

    posting = JobPosting(
        canonical_url="https://boards.greenhouse.io/acme/jobs/1",
        company="Acme",
        title="Backend Intern",
        location="Remote",
        remote_policy="remote",
        fit_score=9,
        skills=["Python", "PostgreSQL"],
        match_reasons=["Python backend workers"],
        summary="Backend role",
    )
    env = EnvSettings(_env_file=None, llm_api_key="test-key", llm_model="gpt-4o-mini")
    app_cfg = AppConfig(
        apply=ApplyConfig(
            tailor_resume=True,
            master_resume_path=Path("candidate/master_resume.example.yaml"),
        )
    )

    # Hallucinated bullet & experience IDs must be dropped; only verified texts render
    fake_llm_content = """
    {
      "skill_categories_order": ["Backend & Data", "HALLUCINATED_CATEGORY", "Languages"],
      "selected_experience_ids": ["exp_parlex", "exp_fake"],
      "selected_project_ids": ["proj_discovery", "proj_fake"],
      "selected_bullet_ids": ["exp_parlex_1", "fake_bullet_999", "proj_discovery_1"]
    }
    """
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_kw: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=fake_llm_content))]
                )
            )
        )
    )
    rendered_html: list[str] = []

    def _fake_pdf(html_doc: str, path: Path) -> None:
        rendered_html.append(html_doc)
        path.write_bytes(b"%PDF-1.4 tailored")

    result_path = tailor_resume_for_job(
        posting,
        Path("candidate/master_resume.example.yaml"),
        out_pdf,
        env,
        app_cfg,
        fallback_resume_path=fallback_pdf,
        llm_client=fake_client,
        pdf_renderer=_fake_pdf,
    )
    assert result_path == out_pdf
    assert out_pdf.exists()
    assert len(rendered_html) == 1
    assert "Built Python and PostgreSQL ingestion workers" in rendered_html[0]
    assert "Designed a deterministic batch pipeline" in rendered_html[0]
    assert "HALLUCINATED_CATEGORY" not in rendered_html[0]
    assert "exp_fake" not in rendered_html[0]
    # Unselected verified bullet exp_parlex_2 should be excluded when >=2 verified bullets matched
    assert "Reduced p95 API latency by 38%" not in rendered_html[0]

    # Missing master_resume.yaml falls back cleanly to profile.resume_path
    missing_res = tailor_resume_for_job(
        posting,
        tmp_path / "missing_master.yaml",
        tmp_path / "out2.pdf",
        env,
        app_cfg,
        fallback_resume_path=fallback_pdf,
    )
    assert missing_res == fallback_pdf

    # PDF render failure also falls back cleanly
    fail_res = tailor_resume_for_job(
        posting,
        Path("candidate/master_resume.example.yaml"),
        tmp_path / "out3.pdf",
        env,
        app_cfg,
        fallback_resume_path=fallback_pdf,
        llm_client=fake_client,
        pdf_renderer=lambda *_a: (_ for _ in ()).throw(RuntimeError("pdf failed")),
    )
    assert fail_res == fallback_pdf


def test_generic_portal_adapter_never_submits_and_blocks_linkedin_indeed(tmp_path: Path) -> None:
    adapter = get_adapter("generic")
    assert isinstance(adapter, GenericPortalAdapter)
    assert detect_ats_type("https://docs.google.com/forms/d/e/123/viewform", allow_generic=True) == "generic"
    assert detect_ats_type("https://www.linkedin.com/jobs/view/123", allow_generic=True) is None
    assert detect_ats_type("https://www.indeed.com/viewjob?jk=abc", allow_generic=True) is None

    with pytest.raises(ValueError, match="Blocked"):
        adapter.normalize_apply_url("https://www.linkedin.com/jobs/view/123")
    with pytest.raises(ValueError, match="Blocked"):
        adapter.normalize_apply_url("https://www.indeed.com/viewjob?jk=123")

    resume_pdf = tmp_path / "resume.pdf"
    resume_pdf.write_bytes(b"%PDF-1.4")
    profile = load_candidate_profile(Path("candidate/profile.example.yaml")).model_copy(
        update={"resume_path": resume_pdf}
    )
    bank = load_answers_bank(Path("candidate/answers_bank.example.yaml"))

    submit_btn = _FakeGateSubmitLoc()
    fake_page = _FakeGatePage(submit_loc=submit_btn)
    fake_page.url = "https://docs.google.com/forms/d/e/123/viewform"
    fake_page.evaluate = lambda *_a, **_kw: []

    outcome = adapter.run(
        fake_page,
        profile,
        bank,
        map_fields,
        dry_run=False,  # Even with dry_run=False, GenericPortalAdapter MUST NOT click Submit
        artifact_dir=tmp_path / "gen_art",
        min_dwell_seconds=0.0,
    )
    assert outcome.status == "needs_human"
    assert "Tier 2 form pre-filled" in (outcome.pending_question or "")
    assert submit_btn.click_count == 0
    assert (tmp_path / "gen_art" / "pre_submit.png").exists()
    assert (tmp_path / "gen_art" / "answers.json").exists()

    blocked_outcome = adapter.run(
        fake_page,
        profile,
        bank,
        map_fields,
        dry_run=False,
        artifact_dir=tmp_path / "gen_blocked",
        min_dwell_seconds=0.0,
        apply_url="https://www.linkedin.com/jobs/view/999",
    )
    assert blocked_outcome.status == "failed"
    assert "blocked domain" in (blocked_outcome.error or "").lower()
