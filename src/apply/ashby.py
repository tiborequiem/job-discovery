"""Ashby ATS auto-apply adapter (`jobs.ashbyhq.com/<slug>/<id>/application`)."""

from __future__ import annotations

import logging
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
    first_interactable,
    upload_resume,
)
from src.apply.browser import detect_captcha_or_verification, is_interactable
from src.apply.mapper import FieldMappingResult, FormField
from src.apply.profile import AnswersBank, CandidateProfile
from src.config import EnvSettings
from src.db import normalize_url

logger = logging.getLogger(__name__)

STANDARD_FIELD_SELECTORS: dict[str, tuple[str, ...]] = {
    "name": (
        "input[name='_systemfield_name']",
        "input#_systemfield_name",
        "input[aria-label*='name' i]",
    ),
    "email": (
        "input[name='_systemfield_email']",
        "input#_systemfield_email",
        "input[type='email']",
    ),
    "phone": (
        "input[name*='phone' i]",
        "input[type='tel']",
    ),
    "location": (
        "input[name*='location' i]",
        "input[aria-label*='location' i]",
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
    "input[type='file'][name*='resume' i]",
    "input[type='file'][id*='resume' i]",
    "input[type='file']",
)

APPLY_TAB_SELECTORS: tuple[str, ...] = (
    "a[href$='/application']",
    "[role='tab']:has-text('Application')",
    "button:has-text('Apply for this job')",
    "button:has-text('Apply')",
)

SUBMIT_SELECTORS: tuple[str, ...] = (
    "button[type='submit']",
    "button:has-text('Submit Application')",
    "button:has-text('Submit')",
)

STANDARD_FIELD_IDS = frozenset({"_systemfield_name", "_systemfield_email"})


def _extract_ashby_button_groups(page: Any) -> list[FormField]:
    """Extract Ashby Yes/No button-group boolean questions."""
    try:
        raw_groups = page.evaluate(
            """() => {
                const groups = document.querySelectorAll('[role="radiogroup"], .ashby-application-form-field-entry');
                const results = [];
                for (let i = 0; i < groups.length; i++) {
                    const g = groups[i];
                    const buttons = Array.from(g.querySelectorAll('button')).filter((b) => {
                        const txt = (b.innerText || '').trim().toLowerCase();
                        return txt === 'yes' || txt === 'no';
                    });
                    if (buttons.length < 2) continue;
                    const rect = g.getBoundingClientRect();
                    if (rect.width < 2 || rect.height < 2) continue;

                    const lblEl = g.querySelector('label, [class*="label"]');
                    const label = ((lblEl && lblEl.innerText) || g.innerText || '').replace(/\\s+/g, ' ').trim();
                    if (!label) continue;
                    g.setAttribute('data-ashby-group-idx', String(i));
                    results.push({
                        field_id: `[data-ashby-group-idx="${i}"]`,
                        label,
                        input_type: 'button_group',
                        required: Boolean(g.querySelector('[aria-required="true"]') || label.includes('*')),
                        options: ['Yes', 'No']
                    });
                }
                return results;
            }"""
        )
    except Exception as exc:
        logger.debug("Ashby button-group extraction failed: %s", exc)
        return []

    fields: list[FormField] = []
    for item in raw_groups or []:
        if isinstance(item, dict):
            try:
                fields.append(FormField.model_validate(item))
            except Exception:
                continue
    return fields


def _fill_ashby_field(page: Any, field: FormField, value: str) -> bool:
    if field.input_type != "button_group":
        return False
    try:
        group = page.locator(field.field_id).first
        if group.count() == 0:
            return False
        target = group.locator(f"button:has-text('{value}')").first
        if target.count() > 0 and is_interactable(target):
            target.click()
            return True
    except Exception as exc:
        logger.debug("Failed to click Ashby button-group %s: %s", field.field_id, exc)
    return False


class AshbyAdapter(BaseATSAdapter):
    """Adapter for Ashby job postings (`jobs.ashbyhq.com`)."""

    ats_type = "ashby"

    def normalize_apply_url(self, url: str) -> str:
        """Ensure Ashby job URLs end with `/application`."""
        norm = normalize_url(url)
        parsed = urlparse(norm)
        path = parsed.path.rstrip("/")
        if not path.lower().endswith("/application"):
            path = f"{path}/application" if path else "/application"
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
    ) -> ApplyOutcome:
        """Click Apply tab if on overview, fill Ashby fields + button groups, and finalize."""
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
            # If landed on overview tab rather than application form, click visible Apply tab/button.
            if first_interactable(page, STANDARD_FIELD_SELECTORS["name"]) is None:
                apply_btn = first_interactable(page, APPLY_TAB_SELECTORS)
                if apply_btn is not None:
                    apply_btn.click()
                    time.sleep(0.6)

            standard_values = {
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

            std_fields = extract_form_fields(
                page,
                skip_ids=STANDARD_FIELD_IDS,
                container_selector="form",
            )
            button_groups = _extract_ashby_button_groups(page)
            seen_ids = {f.field_id for f in std_fields}
            combined_fields = list(std_fields) + [g for g in button_groups if g.field_id not in seen_ids]

            fill_custom_fields(
                page,
                combined_fields,
                profile,
                answers_bank,
                mapper,
                answers_record,
                env=env,
                custom_filler=_fill_ashby_field,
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
