"""Workable ATS auto-apply adapter (`apply.workable.com`)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from src.apply.base import (
    ApplyOutcome,
    BaseATSAdapter,
    extract_form_fields,
    fill_custom_fields,
    fill_standard_fields,
    finalize_application,
    first_interactable,
    upload_resume,
)
from src.apply.browser import detect_captcha_or_verification
from src.apply.mapper import FieldMappingResult
from src.apply.profile import AnswersBank, CandidateProfile
from src.config import EnvSettings
from src.db import normalize_url

STANDARD_FIELD_SELECTORS: dict[str, tuple[str, ...]] = {
    "first_name": (
        "input[name='firstname']",
        "input[data-ui='firstname']",
        "input[name*='first_name' i]",
    ),
    "last_name": (
        "input[name='lastname']",
        "input[data-ui='lastname']",
        "input[name*='last_name' i]",
    ),
    "email": (
        "input[name='email']",
        "input[data-ui='email']",
        "input[type='email']",
    ),
    "phone": (
        "input[name='phone']",
        "input[data-ui='phone']",
        "input[type='tel']",
    ),
    "linkedin_url": (
        "input[name*='linkedin' i]",
        "input[aria-label*='linkedin' i]",
    ),
    "github_url": (
        "input[name*='github' i]",
        "input[aria-label*='github' i]",
    ),
    "portfolio_url": (
        "input[name*='website' i]",
        "input[name*='portfolio' i]",
        "input[aria-label*='website' i]",
    ),
}

RESUME_INPUT_SELECTORS: tuple[str, ...] = (
    "input[type='file'][data-ui='resume']",
    "input[type='file'][name*='resume' i]",
    "input[type='file']",
)

APPLY_BUTTON_SELECTORS: tuple[str, ...] = (
    "[data-ui='apply-button']",
    "button:has-text('Apply for this job')",
    "a:has-text('Apply for this job')",
)

SUBMIT_SELECTORS: tuple[str, ...] = (
    "button[data-ui='submit-application']",
    "button[type='submit']",
    "button:has-text('Submit application')",
)

STANDARD_FIELD_IDS = frozenset({"firstname", "lastname", "email", "phone"})


class WorkableAdapter(BaseATSAdapter):
    """Adapter for Workable job postings (`apply.workable.com`)."""

    ats_type = "workable"

    def normalize_apply_url(self, url: str) -> str:
        """Normalize a Workable job URL (opening `/apply` tab interactively if on overview)."""
        return normalize_url(url)

    def run(
        self,
        page: Any,
        profile: CandidateProfile,
        answers_bank: AnswersBank,
        mapper: Callable[..., list[FieldMappingResult]],
        *,
        dry_run: bool,
        artifact_dir: Path,
        min_dwell_seconds: float = 15.0,
        env: EnvSettings | None = None,
        apply_url: str | None = None,
    ) -> ApplyOutcome:
        """Open Workable apply tab if needed, fill standard + screening fields, and finalize."""
        if not profile.resume_path.exists():
            return ApplyOutcome(
                status="failed",
                error=f"Resume file not found: {profile.resume_path}",
            )

        if apply_url:
            timeout_ms = int((env.request_timeout_seconds if env else 20.0) * 1000)
            page.goto(self.normalize_apply_url(apply_url), wait_until="domcontentloaded", timeout=timeout_ms)

        start_monotonic = time.monotonic()
        answers_record: dict[str, Any] = {
            "ats_type": self.ats_type,
            "apply_url": apply_url or getattr(page, "url", ""),
            "dry_run": dry_run,
            "standard_fields": {},
            "resume_uploaded": False,
            "custom_fields": [],
            "needs_human_required": [],
            "captcha_blocker": None,
        }

        if detect_captcha_or_verification(page) is None:
            if first_interactable(page, STANDARD_FIELD_SELECTORS["first_name"]) is None:
                apply_btn = first_interactable(page, APPLY_BUTTON_SELECTORS)
                if apply_btn is not None:
                    apply_btn.click()
                    time.sleep(0.6)

            standard_values = {
                "first_name": profile.first_name,
                "last_name": profile.last_name,
                "email": profile.email,
                "phone": profile.phone,
                "linkedin_url": profile.linkedin_url,
                "github_url": profile.github_url,
                "portfolio_url": profile.portfolio_url,
            }
            fill_standard_fields(page, STANDARD_FIELD_SELECTORS, standard_values, answers_record)
            upload_resume(page, RESUME_INPUT_SELECTORS, profile.resume_path, answers_record)

            custom_fields = extract_form_fields(
                page,
                skip_ids=STANDARD_FIELD_IDS,
                container_selector="form",
            )
            fill_custom_fields(
                page,
                custom_fields,
                profile,
                answers_bank,
                mapper,
                answers_record,
                env=env,
            )

        return finalize_application(
            page,
            artifact_dir=artifact_dir,
            answers_record=answers_record,
            start_monotonic=start_monotonic,
            min_dwell_seconds=min_dwell_seconds,
            dry_run=dry_run,
            submit_selectors=SUBMIT_SELECTORS,
        )
