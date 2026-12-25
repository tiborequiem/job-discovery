"""Public Telegram channel (`t.me/s/<channel>`) job post fetcher."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urlparse

import httpx

from src.config import TelegramConfig
from src.db import compute_dedup_hash, normalize_url
from src.models import RawJob

_LOCATION_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:📍\s*)?(?:\[\s*)?location\s*:\s*([^\]\n]+)",
    re.IGNORECASE,
)
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>'\"\)\]]+", re.IGNORECASE)
_ATS_SLUG_HOSTS = frozenset({
    "boards.greenhouse.io",
    "job-boards.greenhouse.io",
    "jobs.lever.co",
    "jobs.ashbyhq.com",
    "apply.workable.com",
})
_JOB_BOARD_HOST_SUFFIXES = (
    "greenhouse.io",
    "jobs.lever.co",
    "jobs.ashbyhq.com",
    "apply.workable.com",
    "bamboohr.com",
    "wuzzuf.net",
    "theintern.app",
    "amazon.jobs",
    "myworkdayjobs.com",
    "eightfold.ai",
)
_COMPANY_HIRING_RE = re.compile(
    r"(?:^|\n)\s*([A-Z][A-Za-z0-9&.\-]{1,30}(?:\s+[A-Z][A-Za-z0-9&.\-]{1,20}){0,2})"
    r"\s+is\s+(?:hiring|offering|looking\s+for)\b"
)
_COMPANY_STOPWORDS = frozenset({
    "we",
    "we're",
    "our",
    "they",
    "this",
    "that",
    "here",
    "now",
    "company",
    "team",
    "anyone",
    "someone",
    "if",
})


def extract_outbound_job_urls(text: str) -> list[str]:
    """Extract normalized ATS or known job-board URLs embedded in a Telegram post."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _URL_IN_TEXT_RE.findall(text or ""):
        cleaned = match.rstrip(".,;:!?")
        host = (urlparse(cleaned).hostname or "").lower()
        if not host:
            continue
        if any(host == suffix or host.endswith(f".{suffix}") for suffix in _JOB_BOARD_HOST_SUFFIXES):
            norm = normalize_url(cleaned)
            if norm not in seen:
                seen.add(norm)
                found.append(norm)
    return found


def extract_telegram_company(
    text: str,
    outbound_urls: list[str],
    default_company: str,
) -> str:
    """Infer company name from outbound ATS links or clear hiring lines; else channel slug."""
    for url in outbound_urls:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if host in _ATS_SLUG_HOSTS:
            parts = [p for p in parsed.path.split("/") if p]
            if parts:
                return parts[0]
        if host.endswith(".bamboohr.com"):
            return host.split(".")[0]

    match = _COMPANY_HIRING_RE.search(text or "")
    if match:
        candidate = match.group(1).strip()
        if candidate.lower() not in _COMPANY_STOPWORDS:
            return candidate
    return default_company


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except ValueError:
        return None


class _TelegramChannelParser(HTMLParser):
    """Extract posts (`data-post`, text, outbound links, timestamp) from `t.me/s/<channel>`."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.posts: list[dict[str, Any]] = []
        self._current: dict[str, Any] | None = None
        self._msg_div_depth = 0
        self._text_div_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        classes = set((attr_map.get("class") or "").split())

        if tag == "div":
            if self._current is None and "tgme_widget_message" in classes and attr_map.get("data-post"):
                if "service_message" in classes:
                    return
                self._current = {
                    "post_id": attr_map["data-post"] or "",
                    "text_parts": [],
                    "links": [],
                    "datetime": None,
                }
                self._msg_div_depth = 1
                self._text_div_depth = 0
                return

            if self._current is not None:
                self._msg_div_depth += 1
                if self._text_div_depth > 0:
                    self._text_div_depth += 1
                    self._current["text_parts"].append("\n")
                elif "tgme_widget_message_text" in classes:
                    self._text_div_depth = 1
                return

        if self._current is not None:
            if self._text_div_depth > 0:
                if tag in {"br", "p", "li"}:
                    self._current["text_parts"].append("\n")
                elif tag == "a":
                    href = (attr_map.get("href") or "").strip()
                    if href.startswith(("http://", "https://", "mailto:")) and href not in self._current["links"]:
                        self._current["links"].append(href)
            elif tag == "time" and attr_map.get("datetime"):
                self._current["datetime"] = attr_map["datetime"]

    def handle_endtag(self, tag: str) -> None:
        if self._current is None:
            return
        if tag == "div":
            if self._text_div_depth > 0:
                self._text_div_depth -= 1
            self._msg_div_depth -= 1
            if self._msg_div_depth <= 0:
                if self._current["text_parts"]:
                    self.posts.append(self._current)
                self._current = None
                self._msg_div_depth = 0
                self._text_div_depth = 0

    def handle_data(self, data: str) -> None:
        if self._current is not None and self._text_div_depth > 0:
            self._current["text_parts"].append(data)


def _clean_post_text(parts: list[str]) -> str:
    raw = "".join(parts)
    lines = [line.strip() for line in raw.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _derive_title(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    first = lines[0]
    if len(first) < 40 and len(lines) > 1:
        title = f"{first} — {lines[1]}"
    else:
        title = first
    return title[:160].strip()


def _extract_location(text: str) -> str:
    match = _LOCATION_LINE_RE.search(text)
    if match:
        return match.group(1).strip().rstrip("]")
    return ""


def fetch_telegram_channel(
    client: httpx.Client,
    channel: str,
    *,
    max_age_days: int | None = None,
    now: datetime | None = None,
) -> list[RawJob]:
    """Fetch recent posts from a public Telegram channel (`https://t.me/s/<channel>`)."""
    slug = channel.strip().lstrip("@").strip("/")
    if not slug:
        return []

    url = f"https://t.me/s/{slug}"
    resp = client.get(url)
    resp.raise_for_status()

    parser = _TelegramChannelParser()
    parser.feed(resp.text)
    parser.close()

    cutoff: datetime | None = None
    if max_age_days is not None:
        reference_now = now or datetime.now(UTC)
        cutoff = reference_now - timedelta(days=max_age_days)

    jobs: list[RawJob] = []
    for post in parser.posts:
        post_id = post["post_id"].strip()
        text = _clean_post_text(post["text_parts"])
        if not post_id or not text:
            continue

        posted_at = _parse_iso_datetime(post.get("datetime"))
        if cutoff is not None and posted_at is not None and posted_at < cutoff:
            continue

        title = _derive_title(text)
        if not title:
            continue

        location = _extract_location(text)
        links = [lnk for lnk in post["links"] if not lnk.startswith(f"https://t.me/{slug}?")]
        description = text
        if links:
            description = f"{text}\n\nLinks:\n" + "\n".join(f"- {lnk}" for lnk in links)

        outbound_job_urls = extract_outbound_job_urls(description)
        company = extract_telegram_company(text, outbound_job_urls, slug)
        post_url = normalize_url(f"https://t.me/{post_id}")
        jobs.append(
            RawJob(
                canonical_url=post_url,
                dedup_hash=compute_dedup_hash(company, title, location),
                source="telegram",
                company=company,
                title=title,
                location=location,
                description_text=description,
                posted_at=posted_at,
                raw_id=post_id,
            )
        )
    return jobs


def fetch_all_telegram(
    cfg: TelegramConfig,
    *,
    client: httpx.Client | None = None,
    timeout_seconds: float = 20.0,
    now: datetime | None = None,
) -> tuple[list[RawJob], list[str]]:
    """Fetch posts across all configured public Telegram channels, isolating errors."""
    if not cfg.enabled or not cfg.channels:
        return [], []

    all_jobs: list[RawJob] = []
    errors: list[str] = []

    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds, follow_redirects=True)
    try:
        for channel in cfg.channels:
            try:
                all_jobs.extend(
                    fetch_telegram_channel(
                        active_client,
                        channel,
                        max_age_days=cfg.max_age_days,
                        now=now,
                    )
                )
            except Exception as exc:
                errors.append(f"telegram/{channel}: {exc}")
    finally:
        if owns_client:
            active_client.close()

    return all_jobs, errors
