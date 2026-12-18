"""Lever ATS auto-apply adapter (`jobs.lever.co/<slug>/<id>/apply`)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse, urlunparse

from src.apply.base import (
    ApplyOutcome,
    BaseATSAdapter,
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
    "name": (
        "input[name='name']",
        "input[id='name']",
        "input[aria-label*='full name' i]",
    ),
    "email": (
        "input[name='email']",
        "input[type='email']",
    ),
    "phone": (
        "input[name='phone']",
        "input[type='tel']",
    ),
    "location": (
        "input[name='location']",
        "input[name*='location' i]",
    ),
    "linkedin_url": (
        "input[name='urls[LinkedIn]']",
        "input[name*='linkedin' i]",
    ),
    "github_url": (
        "input[name='urls[GitHub]']",
        "input[name*='github' i]",
    ),
    "portfolio_url": (
        "input[name='urls[Portfolio]']",
        "input[name='urls[Other]']",
        "input[name*='portfolio' i]",
        "input[name*='website' i]",
    ),
}

RESUME_INPUT_SELECTORS: tuple[str, ...] = (
    "input[type='file'][name='resume']",
    "input.application-file-input[type='file']",
    "input[type='file']",
)

SUBMIT_SELECTORS: tuple[str, ...] = (
    "button[data-qa='btn-submit']",
    "button#btn-submit",
    "button.postings-btn[type='submit']",
    "button[type='submit']",
)

STANDARD_FIELD_IDS = frozenset(
    {
        "name",
        "email",
        "phone",
        "location",
        "org",
        "urls[LinkedIn]",
        "urls[GitHub]",
        "urls[Portfolio]",
        "urls[Other]",
    }
)


class LeverAdapter(BaseATSAdapter):
    """Adapter for Lever job postings (`jobs.lever.co`)."""

    ats_type = "lever"

    def normalize_apply_url(self, url: str) -> str:
        """Ensure Lever job URLs end with `/apply`."""
        norm = normalize_url(url)
        parsed = urlparse(norm)
        path = parsed.path.rstrip("/")
        if not path.lower().endswith("/apply"):
            path = f"{path}/apply" if path else "/apply"
        return urlunparse((parsed.scheme, parsed.netloc, path, "", parsed.query, ""))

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
        parse_settle_seconds: float = 1.5,
    ) -> ApplyOutcome:
        """Upload resume first for Lever auto-parse, verify fields, map questions, and finalize."""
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
            # Lever auto-parses resume uploads into standard fields; upload first and let it settle.
            if upload_resume(page, RESUME_INPUT_SELECTORS, profile.resume_path, answers_record):
                if parse_settle_seconds > 0:
                    time.sleep(parse_settle_seconds)

            standard_values = {
                "name": f"{profile.first_name} {profile.last_name}".strip(),
                "email": profile.email,
                "phone": profile.phone,
                "location": profile.location,
                "linkedin_url": profile.linkedin_url,
                "github_url": profile.github_url,
                "portfolio_url": profile.portfolio_url,
            }
            fill_standard_fields(
                page,
                STANDARD_FIELD_SELECTORS,
                standard_values,
                answers_record,
                only_if_empty=True,
            )

            custom_fields = extract_form_fields(
                page,
                skip_ids=STANDARD_FIELD_IDS,
                container_selector="#application-form, form",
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
