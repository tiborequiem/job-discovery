"""Bounded Tier 2 fill-and-pause fallback adapter (`GenericPortalAdapter`)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from src.apply.base import (
    BLOCKED_APPLY_HOSTS,
    ApplyOutcome,
    BaseATSAdapter,
    extract_form_fields,
    fill_custom_fields,
    fill_standard_fields,
    upload_resume,
)
from src.apply.browser import detect_captcha_or_verification, enforce_min_dwell
from src.apply.mapper import FieldMappingResult
from src.apply.profile import AnswersBank, CandidateProfile
from src.config import EnvSettings
from src.db import normalize_url

MAX_GENERIC_FIELDS = 25

STANDARD_FIELD_SELECTORS: dict[str, tuple[str, ...]] = {
    "first_name": (
        "input[name*='first_name' i]",
        "input[name*='firstname' i]",
        "input[autocomplete='given-name']",
    ),
    "last_name": (
        "input[name*='last_name' i]",
        "input[name*='lastname' i]",
        "input[autocomplete='family-name']",
    ),
    "name": (
        "input[name='name' i]",
        "input[aria-label*='full name' i]",
        "input[autocomplete='name']",
    ),
    "email": (
        "input[type='email']",
        "input[name*='email' i]",
        "input[autocomplete='email']",
    ),
    "phone": (
        "input[type='tel']",
        "input[name*='phone' i]",
        "input[autocomplete='tel']",
    ),
    "location": (
        "input[name*='location' i]",
        "input[name*='city' i]",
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
        "input[name*='portfolio' i]",
        "input[name*='website' i]",
    ),
}

RESUME_INPUT_SELECTORS: tuple[str, ...] = (
    "input[type='file'][name*='resume' i]",
    "input[type='file'][id*='resume' i]",
    "input[type='file']",
)

STANDARD_FIELD_IDS = frozenset({"first_name", "last_name", "firstname", "lastname", "name", "email", "phone"})


def is_blocked_url(url: str) -> bool:
    """Return True if URL belongs to a forbidden domain (LinkedIn/Indeed) or lacks HTTP(S) host."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if parsed.scheme.lower() not in {"http", "https"} or not host:
        return True
    return any(blocked in host for blocked in BLOCKED_APPLY_HOSTS)


class GenericPortalAdapter(BaseATSAdapter):
    """Bounded single-pass Tier 2 adapter that pre-fills visible fields and pauses for human submit."""

    ats_type = "generic"

    def normalize_apply_url(self, url: str) -> str:
        """Validate URL is not blocked and return normalized URL."""
        if is_blocked_url(url):
            raise ValueError(f"Blocked or invalid URL for GenericPortalAdapter: {url}")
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
        """Pre-fill up to 25 visible fields, save artifacts, and ALWAYS pause as `needs_human`."""
        target_url = apply_url or getattr(page, "url", "") or ""
        if target_url and is_blocked_url(target_url):
            return ApplyOutcome(
                status="failed",
                error=f"Refused blocked domain URL: {target_url}",
            )

        if not profile.resume_path.exists():
            return ApplyOutcome(
                status="failed",
                error=f"Resume file not found: {profile.resume_path}",
            )

        if apply_url:
            timeout_ms = int((env.request_timeout_seconds if env else 20.0) * 1000)
            page.goto(self.normalize_apply_url(apply_url), wait_until="domcontentloaded", timeout=timeout_ms)

        start_monotonic = time.monotonic()
        artifact_dir.mkdir(parents=True, exist_ok=True)
        pre_submit_path = artifact_dir / "pre_submit.png"
        answers_path = artifact_dir / "answers.json"

        answers_record: dict[str, Any] = {
            "ats_type": self.ats_type,
            "apply_url": target_url,
            "dry_run": dry_run,
            "tier": 2,
            "standard_fields": {},
            "resume_uploaded": False,
            "custom_fields": [],
            "needs_human_required": [],
            "captcha_blocker": None,
        }

        blocker = detect_captcha_or_verification(page)
        if blocker is None:
            standard_values = {
                "first_name": profile.first_name,
                "last_name": profile.last_name,
                "name": f"{profile.first_name} {profile.last_name}".strip(),
                "email": profile.email,
                "phone": profile.phone,
                "location": profile.location,
                "linkedin_url": profile.linkedin_url,
                "github_url": profile.github_url,
                "portfolio_url": profile.portfolio_url,
            }
            fill_standard_fields(page, STANDARD_FIELD_SELECTORS, standard_values, answers_record)
            upload_resume(page, RESUME_INPUT_SELECTORS, profile.resume_path, answers_record)

            remaining_budget = max(0, MAX_GENERIC_FIELDS - len(answers_record["standard_fields"]))
            if remaining_budget > 0:
                custom_fields = extract_form_fields(
                    page,
                    skip_ids=STANDARD_FIELD_IDS,
                    container_selector="form, main, body",
                )[:remaining_budget]
                fill_custom_fields(
                    page,
                    custom_fields,
                    profile,
                    answers_bank,
                    mapper,
                    answers_record,
                    env=env,
                )
            blocker = detect_captcha_or_verification(page)

        enforce_min_dwell(start_monotonic, min_dwell_seconds)

        pending_msg = (
            blocker
            if blocker
            else "Tier 2 form pre-filled — review screenshot and submit manually"
        )
        answers_record["captcha_blocker"] = blocker

        # Hard Safety Invariant: NEVER click Submit in GenericPortalAdapter (even when dry_run=False).
        page.screenshot(path=str(pre_submit_path), full_page=True)
        answers_path.write_text(json.dumps(answers_record, indent=2), encoding="utf-8")

        return ApplyOutcome(
            status="needs_human",
            answers=answers_record,
            pending_question=pending_msg,
            screenshot_path=str(pre_submit_path),
        )
