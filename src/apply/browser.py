"""Stealth Patchright browser helper with honeypot guards and human-paced actions."""

from __future__ import annotations

import logging
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

logger = logging.getLogger(__name__)

CAPTCHA_FRAME_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("challenges.cloudflare.com", "Cloudflare Turnstile challenge"),
    ("turnstile", "Cloudflare Turnstile challenge"),
    ("google.com/recaptcha", "reCAPTCHA challenge"),
    ("recaptcha.net", "reCAPTCHA challenge"),
    ("hcaptcha.com", "hCaptcha challenge"),
)

CAPTCHA_SELECTORS: tuple[tuple[str, str], ...] = (
    ("iframe[src*='challenges.cloudflare.com']", "Cloudflare Turnstile challenge"),
    ("div.cf-turnstile", "Cloudflare Turnstile challenge"),
    ("iframe[src*='recaptcha']", "reCAPTCHA challenge"),
    ("div.g-recaptcha", "reCAPTCHA challenge"),
    ("iframe[src*='hcaptcha']", "hCaptcha challenge"),
    ("div.h-captcha", "hCaptcha challenge"),
    ("input[name*='security_code' i]", "Greenhouse verification/security code prompt"),
    ("input[id*='security_code' i]", "Greenhouse verification/security code prompt"),
)

CAPTCHA_TEXT_MARKERS: tuple[tuple[str, str], ...] = (
    ("verify you are human", "Anti-bot human verification prompt"),
    ("enter the verification code", "Greenhouse verification/security code prompt"),
    ("enter security code", "Greenhouse verification/security code prompt"),
    ("security code sent to your email", "Greenhouse verification/security code prompt"),
)


@contextmanager
def launch_apply_context(
    browser_profile_dir: Path,
    *,
    headless: bool = False,
    channel: str | None = "chrome",
) -> Iterator[tuple[Any, Any]]:
    """Launch a persistent Patchright Chromium context (`no_viewport=True`, no UA overrides)."""
    from patchright.sync_api import sync_playwright

    browser_profile_dir.mkdir(parents=True, exist_ok=True)
    requested_channel = (channel or "").strip() or None
    with sync_playwright() as playwright:
        launch_kwargs: dict[str, Any] = {
            "user_data_dir": str(browser_profile_dir),
            "headless": headless,
            "no_viewport": True,
        }
        if requested_channel:
            try:
                context = playwright.chromium.launch_persistent_context(
                    channel=requested_channel,
                    **launch_kwargs,
                )
            except Exception as exc:
                logger.warning(
                    "Browser channel %r unavailable (%s); falling back to bundled Chromium.",
                    requested_channel,
                    exc,
                )
                context = playwright.chromium.launch_persistent_context(**launch_kwargs)
        else:
            context = playwright.chromium.launch_persistent_context(**launch_kwargs)
        try:
            page = context.pages[0] if context.pages else context.new_page()
            yield context, page
        finally:
            context.close()


def is_interactable(locator: Any) -> bool:
    """Return True only if element is visible, enabled, non-honeypot, and on-screen."""
    try:
        if not locator.is_visible():
            return False
        if hasattr(locator, "is_enabled") and not locator.is_enabled():
            return False
        if locator.get_attribute("aria-hidden") == "true":
            return False
        if locator.get_attribute("tabindex") == "-1":
            return False
        if locator.get_attribute("disabled") is not None:
            return False
        if (locator.get_attribute("type") or "").strip().lower() == "hidden":
            return False
        box = locator.bounding_box()
        if not box:
            return False
        if box.get("width", 0) < 2 or box.get("height", 0) < 2:
            return False
        if box.get("x", -1) < 0 or box.get("y", -1) < 0:
            return False
    except Exception:
        return False
    return True


def human_type(
    locator: Any,
    text: str,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """Focus and enter text at a human pace after verifying the target is not a honeypot."""
    if not is_interactable(locator):
        raise ValueError("Refusing to interact with hidden or off-screen element")

    if hasattr(locator, "scroll_into_view_if_needed"):
        locator.scroll_into_view_if_needed()
    locator.click()

    if hasattr(locator, "fill"):
        locator.fill("")

    if len(text) > 25:
        sleep_fn(random.uniform(0.15, 0.35))
        locator.fill(text)
        return

    for ch in text:
        delay_ms = random.randint(40, 105)
        if hasattr(locator, "press_sequentially"):
            locator.press_sequentially(ch, delay=delay_ms)
        else:
            locator.type(ch, delay=delay_ms)
            sleep_fn(delay_ms / 1000.0)


def enforce_min_dwell(
    start_monotonic: float,
    min_seconds: float,
    *,
    monotonic_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> float:
    """Sleep remaining jittered dwell time so form stays open at least `min_seconds`."""
    if min_seconds <= 0:
        return 0.0
    elapsed = max(0.0, monotonic_fn() - start_monotonic)
    if elapsed >= min_seconds:
        return 0.0
    remaining = (min_seconds - elapsed) + random.uniform(0.2, 1.2)
    sleep_fn(remaining)
    return remaining


def detect_captcha_or_verification(page: Any) -> str | None:
    """Detect visible CAPTCHA or verification code gates without bypassing them."""
    try:
        frames = getattr(page, "frames", []) or []
        for frame in frames:
            frame_url = (getattr(frame, "url", "") or "").lower()
            frame_name = (getattr(frame, "name", "") or "").lower()
            combined = f"{frame_url} {frame_name}"
            for needle, description in CAPTCHA_FRAME_KEYWORDS:
                if needle in combined:
                    return f"Detected {description}"
    except Exception:
        pass

    for selector, description in CAPTCHA_SELECTORS:
        try:
            loc = page.locator(selector).first
            if loc.count() > 0 and loc.is_visible():
                return f"Detected {description}"
        except Exception:
            continue

    try:
        body_text = (page.locator("body").inner_text(timeout=1500) or "").lower()
        for needle, description in CAPTCHA_TEXT_MARKERS:
            if needle in body_text:
                return f"Detected {description}"
    except Exception:
        pass

    return None
