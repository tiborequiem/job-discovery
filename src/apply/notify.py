"""Instant error-isolated notifications for `needs_human` and `submitted` apply events."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx

from src.apply.base import ApplyOutcome
from src.config import ApplyConfig, EnvSettings

logger = logging.getLogger(__name__)


def _format_notification_text(
    app_record: dict[str, Any],
    outcome: ApplyOutcome,
    ui_base_url: str,
) -> tuple[str, str]:
    company = str(app_record.get("company") or app_record.get("company_norm") or "Unknown Company")
    title = str(app_record.get("title") or "Role")
    apply_url = str(app_record.get("apply_url") or app_record.get("canonical_url") or "")
    status = outcome.status

    heading = f"[{status.upper()}] {company} — {title}"
    lines = [
        heading,
        f"Status: {status}",
    ]
    if outcome.pending_question:
        lines.append(f"Action needed: {outcome.pending_question}")
    if outcome.error:
        lines.append(f"Error: {outcome.error}")
    if apply_url:
        lines.append(f"Apply URL: {apply_url}")
    if ui_base_url.strip():
        lines.append(f"Web UI: {ui_base_url.rstrip('/')}")
    return heading, "\n".join(lines)


def _send_telegram(
    *,
    bot_token: str,
    chat_id: str,
    text: str,
    screenshot_path: str | None,
) -> None:
    base = f"https://api.telegram.org/bot{bot_token}"
    shot = Path(screenshot_path) if screenshot_path else None
    if shot is not None and shot.is_file():
        img_bytes = shot.read_bytes()
        resp = httpx.post(
            f"{base}/sendPhoto",
            data={"chat_id": chat_id, "caption": text[:1024]},
            files={"photo": (shot.name, img_bytes, "image/png")},
            timeout=10.0,
        )
        resp.raise_for_status()
        return

    resp = httpx.post(
        f"{base}/sendMessage",
        json={
            "chat_id": chat_id,
            "text": text,
            "disable_web_page_preview": True,
        },
        timeout=10.0,
    )
    resp.raise_for_status()


def _send_desktop(heading: str, body: str, status: str) -> bool:
    binary = shutil.which("notify-send")
    if not binary:
        return False
    urgency = "critical" if status == "needs_human" else "normal"
    subprocess.Popen(
        [binary, "-u", urgency, heading, body],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return True


def notify_application_event(
    app_record: dict[str, Any],
    outcome: ApplyOutcome,
    env: EnvSettings,
    cfg: ApplyConfig,
) -> bool:
    """Send configured alerts for `outcome.status` without ever raising on failure."""
    allowed = {s.strip().lower() for s in cfg.notifications.notify_on}
    if outcome.status not in allowed:
        return False

    heading, body = _format_notification_text(app_record, outcome, cfg.notifications.ui_base_url)
    sent_any = False

    if cfg.notifications.telegram_enabled:
        token = env.notify_telegram_bot_token.strip()
        chat_id = env.notify_telegram_chat_id.strip()
        if token and chat_id:
            try:
                _send_telegram(
                    bot_token=token,
                    chat_id=chat_id,
                    text=body,
                    screenshot_path=outcome.screenshot_path,
                )
                sent_any = True
            except Exception as exc:
                logger.warning("Telegram notification failed (ignored): %s", exc)
        else:
            logger.warning(
                "Telegram notifications enabled but NOTIFY_TELEGRAM_BOT_TOKEN / NOTIFY_TELEGRAM_CHAT_ID missing."
            )

    if cfg.notifications.desktop_enabled:
        try:
            if _send_desktop(heading, body, outcome.status):
                sent_any = True
        except Exception as exc:
            logger.warning("Desktop notification failed (ignored): %s", exc)

    return sent_any
