"""Shared ATS auto-apply base class, live submission gate, helpers, and registry."""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence
from urllib.parse import urlparse

from src.apply.browser import (
    detect_captcha_or_verification,
    enforce_min_dwell,
    human_type,
    is_interactable,
)
from src.apply.mapper import FieldMappingResult, FormField
from src.apply.profile import AnswersBank, CandidateProfile
from src.config import EnvSettings

logger = logging.getLogger(__name__)

BLOCKED_APPLY_HOSTS = ("linkedin.com", "indeed.com")
SUPPORTED_ATS_TYPES = frozenset({"greenhouse", "lever", "ashby", "workable"})

CONFIRMATION_TEXT_MARKERS: tuple[str, ...] = (
    "application submitted",
    "thank you for applying",
    "thank you for your application",
    "we have received your application",
    "your application has been received",
    "application has been submitted",
    "successfully submitted",
    "you have applied",
)

CONFIRMATION_URL_MARKERS: tuple[str, ...] = (
    "confirmation",
    "thank-you",
    "thank_you",
    "thanks",
    "submitted",
    "success",
)

VALIDATION_ERROR_SELECTORS: tuple[str, ...] = (
    "[aria-invalid='true']",
    "[role='alert']",
    ".error-message",
    ".field-error",
    ".application-error",
    ".form-error",
    ".error:not(input):not(select):not(textarea)",
)


@dataclass(slots=True)
class ApplyOutcome:
    """Result of executing an ATS adapter in dry-run or live submission mode."""

    status: Literal["dry_run_ready", "submitted", "needs_human", "failed"]
    answers: dict[str, Any] = field(default_factory=dict)
    pending_question: str | None = None
    screenshot_path: str | None = None
    error: str | None = None


class BaseATSAdapter(ABC):
    """Abstract base class for Tier 1 ATS auto-apply adapters."""

    ats_type: str = ""

    @abstractmethod
    def normalize_apply_url(self, url: str) -> str:
        """Return the canonical direct application form URL for this ATS."""

    @abstractmethod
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
    ) -> ApplyOutcome:
        """Fill the application form and optionally perform gated live submission."""


def detect_ats_type(
    url: str,
    source: str = "",
    *,
    allow_generic: bool = False,
) -> str | None:
    """Detect supported ATS type from `url` (or `source`), blocking LinkedIn/Indeed."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if parsed.scheme.lower() not in {"http", "https"} or not host:
        return None
    if any(blocked in host for blocked in BLOCKED_APPLY_HOSTS):
        return None
    if host.endswith(".greenhouse.io") or host == "greenhouse.io":
        return "greenhouse"
    if host == "jobs.lever.co" or host.endswith(".lever.co"):
        return "lever"
    if host == "jobs.ashbyhq.com" or host.endswith(".ashbyhq.com"):
        return "ashby"
    if host == "apply.workable.com" or host.endswith(".workable.com"):
        return "workable"
    src_norm = source.strip().lower()
    if src_norm in SUPPORTED_ATS_TYPES:
        return src_norm
    if allow_generic:
        return "generic"
    return None


def get_adapter(ats_type: str) -> BaseATSAdapter:
    """Return an instantiated adapter for `ats_type`."""
    from src.apply.ashby import AshbyAdapter
    from src.apply.generic import GenericPortalAdapter
    from src.apply.greenhouse import GreenhouseAdapter
    from src.apply.lever import LeverAdapter
    from src.apply.workable import WorkableAdapter

    registry: dict[str, type[BaseATSAdapter]] = {
        "greenhouse": GreenhouseAdapter,
        "lever": LeverAdapter,
        "ashby": AshbyAdapter,
        "workable": WorkableAdapter,
        "generic": GenericPortalAdapter,
    }
    key = ats_type.strip().lower()
    adapter_cls = registry.get(key)
    if adapter_cls is None:
        raise ValueError(f"Unsupported ATS adapter: {ats_type}")
    return adapter_cls()


def first_interactable(page: Any, selectors: Sequence[str]) -> Any | None:
    """Return the first matching interactable locator for `selectors`, or None."""
    for selector in selectors:
        try:
            loc = page.locator(selector).first
            if loc.count() > 0 and is_interactable(loc):
                return loc
        except Exception:
            continue
    return None


def fill_standard_fields(
    page: Any,
    field_selectors: dict[str, Sequence[str]],
    standard_values: dict[str, str],
    answers_record: dict[str, Any],
    *,
    only_if_empty: bool = False,
) -> None:
    """Fill standard candidate profile fields when visible and interactable."""
    std_out = answers_record.setdefault("standard_fields", {})
    for key, value in standard_values.items():
        cleaned = value.strip()
        if not cleaned or key not in field_selectors:
            continue
        loc = first_interactable(page, field_selectors[key])
        if loc is None:
            continue
        if only_if_empty and hasattr(loc, "input_value"):
            try:
                if (loc.input_value() or "").strip():
                    std_out[key] = "[AUTO_PARSED]"
                    continue
            except Exception:
                pass
        human_type(loc, cleaned)
        std_out[key] = "[REDACTED]" if key in {"email", "phone"} else cleaned


def upload_resume(
    page: Any,
    resume_selectors: Sequence[str],
    resume_path: Path,
    answers_record: dict[str, Any],
) -> bool:
    """Attach `resume_path` to the first matching file input."""
    for selector in resume_selectors:
        try:
            file_loc = page.locator(selector).first
            if file_loc.count() > 0:
                file_loc.set_input_files(str(resume_path))
                answers_record["resume_uploaded"] = True
                return True
        except Exception:
            continue
    return False


def extract_form_fields(
    page: Any,
    *,
    skip_ids: frozenset[str] = frozenset(),
    container_selector: str = "form",
) -> list[FormField]:
    """Extract visible custom form controls (`input`, `select`, `textarea`) via DOM inspection."""
    try:
        raw_fields = page.evaluate(
            """([containerSel, skipList]) => {
                const container = document.querySelector(containerSel) || document.body;
                if (!container) return [];
                const skipSet = new Set(skipList.map((s) => s.toLowerCase()));
                const results = [];
                const seen = new Set();
                const controls = container.querySelectorAll('input, select, textarea');

                for (const el of controls) {
                    const tag = el.tagName.toLowerCase();
                    const type = (el.getAttribute('type') || tag).toLowerCase();
                    if (['hidden', 'file', 'submit', 'button', 'reset'].includes(type)) continue;
                    const rawId = el.id || el.name || '';
                    if (!rawId || seen.has(rawId) || skipSet.has(rawId.toLowerCase())) continue;
                    if (el.getAttribute('aria-hidden') === 'true' || el.getAttribute('tabindex') === '-1' || el.disabled) continue;
                    const rect = el.getBoundingClientRect();
                    if (rect.width < 2 || rect.height < 2 || rect.x < 0 || rect.y < 0) continue;

                    let label = el.getAttribute('aria-label') || '';
                    if (!label && el.id) {
                        const lbl = container.querySelector(`label[for="${CSS.escape(el.id)}"]`);
                        if (lbl) label = lbl.innerText || '';
                    }
                    if (!label) {
                        const parentLabel = el.closest('label, .field, .application-question, [data-qa="custom-question"]');
                        if (parentLabel) label = parentLabel.innerText || '';
                    }
                    label = label.replace(/\\s+/g, ' ').trim();
                    if (!label) continue;

                    const options = [];
                    if (tag === 'select') {
                        for (const opt of el.options) {
                            const txt = (opt.textContent || '').trim();
                            if (txt && !/^select\\b/i.test(txt) && txt !== '--') options.push(txt);
                        }
                    } else if (type === 'radio' && el.name) {
                        const radios = container.querySelectorAll(`input[type="radio"][name="${CSS.escape(el.name)}"]`);
                        for (const r of radios) {
                            const rLabel = (r.closest('label')?.innerText || r.value || '').replace(/\\s+/g, ' ').trim();
                            if (rLabel) options.push(rLabel);
                        }
                    }

                    seen.add(rawId);
                    results.push({
                        field_id: el.id ? `#${el.id}` : `[name="${el.name}"]`,
                        label,
                        input_type: type,
                        required: Boolean(el.required || el.getAttribute('aria-required') === 'true' || label.includes('*')),
                        options
                    });
                }
                return results;
            }""",
            [container_selector, list(skip_ids)],
        )
    except Exception as exc:
        logger.debug("Custom field extraction failed: %s", exc)
        return []

    fields: list[FormField] = []
    for item in raw_fields or []:
        if not isinstance(item, dict):
            continue
        try:
            fields.append(FormField.model_validate(item))
        except Exception:
            continue
    return fields


def fill_single_custom_field(page: Any, field: FormField, value: str) -> bool:
    """Fill a single mapped custom field according to its input type."""
    try:
        locator = page.locator(field.field_id).first
        if locator.count() == 0 or not is_interactable(locator):
            return False
        if field.input_type == "select":
            try:
                locator.select_option(label=value)
                return True
            except Exception:
                locator.select_option(value=value)
                return True
        if field.input_type == "checkbox":
            should_check = value.strip().lower() in {"yes", "true", "1", "checked"}
            if should_check and not locator.is_checked():
                locator.check()
            return True
        if field.input_type == "radio":
            name_attr = locator.get_attribute("name")
            if name_attr:
                group = page.locator(f"input[type='radio'][name='{name_attr}']")
                for idx in range(group.count()):
                    candidate = group.nth(idx)
                    cand_val = (candidate.get_attribute("value") or "").strip().lower()
                    if cand_val == value.strip().lower() and is_interactable(candidate):
                        candidate.check()
                        return True
            locator.check()
            return True
        human_type(locator, value)
        return True
    except Exception as exc:
        logger.debug("Failed to fill custom field %s: %s", field.field_id, exc)
        return False


def fill_custom_fields(
    page: Any,
    custom_fields: Sequence[FormField],
    profile: CandidateProfile,
    answers_bank: AnswersBank,
    mapper: Callable[..., list[FieldMappingResult]],
    answers_record: dict[str, Any],
    *,
    env: EnvSettings | None = None,
    custom_filler: Callable[[Any, FormField, str], bool] | None = None,
) -> list[str]:
    """Run `mapper` on `custom_fields`, fill confident answers, and return required `NEEDS_HUMAN` labels."""
    if not custom_fields:
        return []

    mappings = mapper(custom_fields, profile, answers_bank, env=env)
    fields_by_id = {f.field_id: f for f in custom_fields}
    needs_human_required: list[str] = answers_record.setdefault("needs_human_required", [])
    custom_out: list[dict[str, Any]] = answers_record.setdefault("custom_fields", [])

    for mapping in mappings:
        field_obj = fields_by_id[mapping.field_id]
        filled = False
        if mapping.action == "FILL" and mapping.value is not None:
            if custom_filler is not None:
                filled = custom_filler(page, field_obj, mapping.value)
            if not filled:
                filled = fill_single_custom_field(page, field_obj, mapping.value)

        custom_out.append(
            {
                "field_id": mapping.field_id,
                "label": mapping.label,
                "required": field_obj.required,
                "action": mapping.action,
                "value": mapping.value,
                "source": mapping.source,
                "reason": mapping.reason,
                "filled": filled,
            }
        )
        if field_obj.required and (mapping.action == "NEEDS_HUMAN" or not filled):
            needs_human_required.append(mapping.label)

    return needs_human_required


def _collect_visible_validation_errors(page: Any) -> list[str]:
    errors: list[str] = []
    for selector in VALIDATION_ERROR_SELECTORS:
        try:
            loc = page.locator(selector)
            count = loc.count()
            for idx in range(min(count, 5)):
                item = loc.nth(idx)
                if not item.is_visible():
                    continue
                if selector == "[aria-invalid='true']":
                    err_msg = item.get_attribute("aria-label") or item.get_attribute("name") or "Invalid required field"
                    errors.append(f"Validation error on {err_msg}")
                else:
                    text = (item.inner_text(timeout=500) or "").strip()
                    if text:
                        errors.append(text)
        except Exception:
            continue
    return list(dict.fromkeys(errors))


def _has_confirmation_signal(page: Any, submit_loc: Any, pre_submit_url: str) -> bool:
    try:
        current_url = (getattr(page, "url", "") or "").lower()
        if current_url and current_url != pre_submit_url.lower():
            if any(marker in current_url for marker in CONFIRMATION_URL_MARKERS):
                return True
    except Exception:
        pass

    try:
        body_text = (page.locator("body").inner_text(timeout=1000) or "").lower()
        if any(marker in body_text for marker in CONFIRMATION_TEXT_MARKERS):
            return True
    except Exception:
        pass

    try:
        if submit_loc.count() == 0 or not submit_loc.is_visible():
            if not _collect_visible_validation_errors(page):
                return True
    except Exception:
        pass

    return False


def finalize_application(
    page: Any,
    *,
    artifact_dir: Path,
    answers_record: dict[str, Any],
    start_monotonic: float,
    min_dwell_seconds: float,
    dry_run: bool,
    submit_selectors: Sequence[str],
    sleep_fn: Callable[[float], None] = time.sleep,
    confirm_timeout_seconds: float = 12.0,
    confirm_poll_interval: float = 0.5,
) -> ApplyOutcome:
    """Enforce the 4-condition live submission gate, save artifacts, and verify submission."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    pre_submit_path = artifact_dir / "pre_submit.png"
    post_submit_path = artifact_dir / "post_submit.png"
    error_state_path = artifact_dir / "error_state.png"
    answers_path = artifact_dir / "answers.json"

    enforce_min_dwell(start_monotonic, min_dwell_seconds, sleep_fn=sleep_fn)

    blocker = detect_captcha_or_verification(page)
    needs_human_required: list[str] = list(answers_record.get("needs_human_required") or [])
    pending_question: str | None = None
    if blocker:
        pending_question = blocker
        answers_record["captcha_blocker"] = blocker
    elif needs_human_required:
        pending_question = "; ".join(needs_human_required)

    # Always capture pre_submit.png and answers.json before any submit action.
    page.screenshot(path=str(pre_submit_path), full_page=True)
    answers_path.write_text(json.dumps(answers_record, indent=2), encoding="utf-8")

    # Safety Gate checks (Conditions 1-3)
    if pending_question:
        return ApplyOutcome(
            status="needs_human",
            answers=answers_record,
            pending_question=pending_question,
            screenshot_path=str(pre_submit_path),
        )

    if dry_run:
        return ApplyOutcome(
            status="dry_run_ready",
            answers=answers_record,
            screenshot_path=str(pre_submit_path),
        )

    submit_loc = first_interactable(page, submit_selectors)
    if submit_loc is None:
        page.screenshot(path=str(error_state_path), full_page=True)
        return ApplyOutcome(
            status="needs_human",
            answers=answers_record,
            pending_question="Submit button not found or not interactable",
            screenshot_path=str(error_state_path),
        )

    pre_submit_url = getattr(page, "url", "") or ""
    # Single pointer click only — never retry Submit blindly.
    submit_loc.click()

    deadline = time.monotonic() + max(confirm_poll_interval, confirm_timeout_seconds)
    while True:
        validation_errors = _collect_visible_validation_errors(page)
        if validation_errors:
            msg = "; ".join(validation_errors[:3])
            answers_record["validation_errors"] = validation_errors
            answers_path.write_text(json.dumps(answers_record, indent=2), encoding="utf-8")
            page.screenshot(path=str(error_state_path), full_page=True)
            return ApplyOutcome(
                status="needs_human",
                answers=answers_record,
                pending_question=msg,
                screenshot_path=str(error_state_path),
            )

        if _has_confirmation_signal(page, submit_loc, pre_submit_url):
            answers_record["submitted"] = True
            answers_path.write_text(json.dumps(answers_record, indent=2), encoding="utf-8")
            page.screenshot(path=str(post_submit_path), full_page=True)
            return ApplyOutcome(
                status="submitted",
                answers=answers_record,
                screenshot_path=str(post_submit_path),
            )

        if time.monotonic() >= deadline:
            break
        sleep_fn(confirm_poll_interval)

    page.screenshot(path=str(error_state_path), full_page=True)
    return ApplyOutcome(
        status="needs_human",
        answers=answers_record,
        pending_question="Ambiguous post-submit state (confirmation not detected)",
        screenshot_path=str(error_state_path),
    )
