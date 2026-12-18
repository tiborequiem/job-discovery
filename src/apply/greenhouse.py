"""Greenhouse ATS auto-apply adapter supporting dry-run and gated live submission."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from src.apply.base import (
    ApplyOutcome,
    BaseATSAdapter,
    detect_ats_type,
    extract_form_fields,
    fill_custom_fields,
    fill_standard_fields,
    finalize_application,
    upload_resume,
)
from src.apply.browser import detect_captcha_or_verification
from src.apply.mapper import FieldMappingResult
from src.apply.profile import AnswersBank, CandidateProfile
from src.config import EnvSettings
from src.db import normalize_url

STANDARD_FIELD_SELECTORS: dict[str, tuple[str, ...]] = {
    "first_name": (
        "input#first_name",
        "input[name='first_name']",
        "input[name*='first_name' i]",
        "input[autocomplete='given-name']",
    ),
    "last_name": (
        "input#last_name",
        "input[name='last_name']",
        "input[name*='last_name' i]",
        "input[autocomplete='family-name']",
    ),
    "email": (
        "input#email",
        "input[name='email']",
        "input[name*='email' i]",
        "input[type='email']",
    ),
    "phone": (
        "input#phone",
        "input[name='phone']",
        "input[name*='phone' i]",
        "input[type='tel']",
    ),
    "linkedin_url": (
        "input[name*='linkedin' i]",
        "input[id*='linkedin' i]",
        "input[aria-label*='linkedin' i]",
    ),
    "github_url": (
        "input[name*='github' i]",
        "input[id*='github' i]",
        "input[aria-label*='github' i]",
    ),
    "portfolio_url": (
        "input[name*='portfolio' i]",
        "input[name*='website' i]",
        "input[id*='website' i]",
        "input[aria-label*='website' i]",
    ),
}

RESUME_INPUT_SELECTORS: tuple[str, ...] = (
    "input[type='file'][id*='resume' i]",
    "input[type='file'][name*='resume' i]",
    "input[type='file'][data-field*='resume' i]",
    "input[type='file']",
)

SUBMIT_SELECTORS: tuple[str, ...] = (
    "input#submit_app",
    "button#submit_app",
    "button[type='submit']",
    "input[type='submit']",
)

STANDARD_FIELD_IDS = frozenset({"first_name", "last_name", "email", "phone"})

__all__ = ["GreenhouseAdapter", "detect_ats_type"]


class GreenhouseAdapter(BaseATSAdapter):
    """Adapter for standard Greenhouse boards (`boards.greenhouse.io` / `job-boards.greenhouse.io`)."""

    ats_type = "greenhouse"

    def normalize_apply_url(self, url: str) -> str:
        """Normalize a Greenhouse job URL while preserving board/job parameters."""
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
        """Fill Greenhouse form fields, upload resume, map custom questions, and finalize."""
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
                container_selector="#application_form, form",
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
