"""Public ATS JSON fetchers for Greenhouse, Lever, and Ashby."""

from __future__ import annotations

import html
import re
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import Any

import httpx

from src.config import AtsBoardsConfig
from src.db import compute_dedup_hash, normalize_url
from src.models import RawJob


class _HTMLTextExtractor(HTMLParser):
    """Minimal stdlib HTML-to-plain-text extractor."""

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"p", "br", "li", "div", "h1", "h2", "h3", "h4"}:
            self._parts.append("\n")

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [line.strip() for line in raw.splitlines()]
        cleaned = "\n".join(line for line in lines if line)
        return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def html_to_text(raw_html: str) -> str:
    """Convert an HTML fragment into clean plain text."""
    if not raw_html:
        return ""
    unescaped = html.unescape(raw_html)
    parser = _HTMLTextExtractor()
    parser.feed(unescaped)
    parser.close()
    return parser.get_text()


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except ValueError:
        return None


def _parse_epoch_ms(value: int | float | None) -> datetime | None:
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(float(value) / 1000.0, tz=UTC)
    except (ValueError, TypeError, OverflowError):
        return None


def _build_raw_job(
    *,
    url: str,
    source: str,
    company: str,
    title: str,
    location: str,
    description_text: str,
    posted_at: datetime | None,
    raw_id: str | None,
) -> RawJob:
    norm_url = normalize_url(url)
    return RawJob(
        canonical_url=norm_url,
        dedup_hash=compute_dedup_hash(company, title, location),
        source=source,  # type: ignore[arg-type]
        company=company,
        title=title.strip(),
        location=location.strip(),
        description_text=description_text.strip(),
        posted_at=posted_at,
        raw_id=raw_id,
    )


def fetch_greenhouse(client: httpx.Client, slug: str) -> list[RawJob]:
    """Fetch public jobs from a Greenhouse board."""
    url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"
    resp = client.get(url)
    resp.raise_for_status()
    payload: dict[str, Any] = resp.json()

    jobs: list[RawJob] = []
    for item in payload.get("jobs", []):
        job_url = item.get("absolute_url")
        title = item.get("title")
        if not job_url or not title:
            continue

        loc_obj = item.get("location") or {}
        location = loc_obj.get("name", "") if isinstance(loc_obj, dict) else ""
        description = html_to_text(item.get("content") or "")
        posted_at = _parse_iso_datetime(item.get("updated_at"))
        raw_id = str(item["id"]) if item.get("id") is not None else None

        jobs.append(
            _build_raw_job(
                url=job_url,
                source="greenhouse",
                company=slug,
                title=title,
                location=location,
                description_text=description,
                posted_at=posted_at,
                raw_id=raw_id,
            )
        )
    return jobs


def fetch_lever(client: httpx.Client, slug: str) -> list[RawJob]:
    """Fetch public jobs from a Lever postings board."""
    url = f"https://api.lever.co/v0/postings/{slug}?mode=json"
    resp = client.get(url)
    resp.raise_for_status()
    payload: list[dict[str, Any]] = resp.json()

    jobs: list[RawJob] = []
    for item in payload:
        job_url = item.get("hostedUrl") or item.get("applyUrl")
        title = item.get("text")
        if not job_url or not title:
            continue

        categories = item.get("categories") or {}
        location = categories.get("location", "") if isinstance(categories, dict) else ""

        description = (item.get("descriptionPlain") or "").strip()
        if not description and item.get("description"):
            description = html_to_text(item["description"])

        extra_sections = []
        for section in item.get("lists") or []:
            heading = section.get("text", "")
            content = html_to_text(section.get("content") or "")
            if heading or content:
                extra_sections.append(f"{heading}\n{content}".strip())
        if extra_sections:
            description = "\n\n".join(part for part in [description, *extra_sections] if part)

        posted_at = _parse_epoch_ms(item.get("createdAt"))
        raw_id = str(item["id"]) if item.get("id") is not None else None

        jobs.append(
            _build_raw_job(
                url=job_url,
                source="lever",
                company=slug,
                title=title,
                location=location,
                description_text=description,
                posted_at=posted_at,
                raw_id=raw_id,
            )
        )
    return jobs


def fetch_ashby(client: httpx.Client, slug: str) -> list[RawJob]:
    """Fetch public jobs from an Ashby job board."""
    url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
    resp = client.get(url)
    resp.raise_for_status()
    payload: dict[str, Any] = resp.json()

    jobs: list[RawJob] = []
    for item in payload.get("jobs", []):
        job_url = item.get("jobUrl") or item.get("applyUrl")
        title = item.get("title")
        if not job_url or not title:
            continue

        location = item.get("location") or ""
        if not location and item.get("isRemote"):
            location = "Remote"

        description = (item.get("descriptionPlain") or "").strip()
        if not description and item.get("descriptionHtml"):
            description = html_to_text(item["descriptionHtml"])

        posted_at = _parse_iso_datetime(item.get("publishedAt"))
        raw_id = str(item["id"]) if item.get("id") is not None else None

        jobs.append(
            _build_raw_job(
                url=job_url,
                source="ashby",
                company=slug,
                title=title,
                location=location,
                description_text=description,
                posted_at=posted_at,
                raw_id=raw_id,
            )
        )
    return jobs


def _workable_locations(item: dict[str, Any]) -> list[str]:
    locs: list[str] = []
    if item.get("telecommuting"):
        locs.append("Remote")

    for entry in item.get("locations") or []:
        if not isinstance(entry, dict) or entry.get("hidden"):
            continue
        parts = [
            str(entry.get(k) or "").strip()
            for k in ("city", "region", "country")
        ]
        label = ", ".join(p for p in parts if p)
        if label and label not in locs:
            locs.append(label)

    if not locs or (len(locs) == 1 and locs[0] == "Remote"):
        parts = [str(item.get(k) or "").strip() for k in ("city", "state", "country")]
        fallback = ", ".join(p for p in parts if p)
        if fallback and fallback not in locs:
            locs.append(fallback)
    return locs


def fetch_workable(client: httpx.Client, slug: str) -> list[RawJob]:
    """Fetch public jobs from a Workable widget board (`?details=true`)."""
    url = f"https://apply.workable.com/api/v1/widget/accounts/{slug}?details=true"
    resp = client.get(url)
    resp.raise_for_status()
    payload: dict[str, Any] = resp.json()

    # Workable emits one row per location for multi-location postings; merge locations by URL.
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for item in payload.get("jobs", []):
        job_url = item.get("url") or item.get("shortlink") or item.get("application_url")
        title = (item.get("title") or "").strip()
        if not job_url or not title:
            continue

        norm_url = normalize_url(job_url)
        item_locs = _workable_locations(item)
        if norm_url in merged:
            existing_locs = merged[norm_url]["locs"]
            for loc in item_locs:
                if loc not in existing_locs:
                    existing_locs.append(loc)
            continue

        emp_type = str(item.get("employment_type") or "").strip()
        if emp_type.lower() == "internship" and "intern" not in title.lower():
            title = f"{title} (Internship)"

        merged[norm_url] = {
            "url": norm_url,
            "title": title,
            "locs": item_locs,
            "description": html_to_text(item.get("description") or ""),
            "posted_at": _parse_iso_datetime(item.get("published_on") or item.get("created_at")),
            "raw_id": str(item["shortcode"]) if item.get("shortcode") else None,
        }
        order.append(norm_url)

    return [
        _build_raw_job(
            url=merged[url_key]["url"],
            source="workable",
            company=slug,
            title=merged[url_key]["title"],
            location="; ".join(merged[url_key]["locs"]),
            description_text=merged[url_key]["description"],
            posted_at=merged[url_key]["posted_at"],
            raw_id=merged[url_key]["raw_id"],
        )
        for url_key in order
    ]


def _bamboohr_location(item: dict[str, Any]) -> str:
    parts: list[str] = []
    for source_key in ("atsLocation", "location"):
        loc = item.get(source_key)
        if not isinstance(loc, dict):
            continue
        parts = [
            str(loc.get(k) or "").strip()
            for k in ("city", "state", "country", "addressCountry")
            if str(loc.get(k) or "").strip()
        ]
        if parts:
            break
    label = ", ".join(parts)
    is_remote = bool(item.get("isRemote")) or str(item.get("locationType") or "") == "1"
    if is_remote and "remote" not in label.lower():
        label = f"Remote; {label}" if label else "Remote"
    return label


def fetch_bamboohr(client: httpx.Client, slug: str) -> list[RawJob]:
    """Fetch public jobs from a BambooHR careers board (`careers/list` + `detail`)."""
    base = f"https://{slug}.bamboohr.com/careers"
    headers = {"Accept": "application/json"}
    resp = client.get(f"{base}/list", headers=headers)
    resp.raise_for_status()
    payload: dict[str, Any] = resp.json()

    jobs: list[RawJob] = []
    for item in payload.get("result", []):
        job_id = item.get("id")
        title = str(item.get("jobOpeningName") or "").strip()
        if not job_id or not title:
            continue

        job_url = f"{base}/{job_id}"
        location = _bamboohr_location(item)
        description = ""
        posted_at: datetime | None = None

        try:
            detail_resp = client.get(f"{base}/{job_id}/detail", headers=headers)
            if detail_resp.status_code == 200:
                opening = (detail_resp.json().get("result") or {}).get("jobOpening") or {}
                job_url = str(opening.get("jobOpeningShareUrl") or job_url).strip()
                description = html_to_text(str(opening.get("description") or ""))
                posted_at = _parse_iso_datetime(opening.get("datePosted"))
        except Exception:
            pass

        jobs.append(
            _build_raw_job(
                url=job_url,
                source="bamboohr",
                company=slug,
                title=title,
                location=location,
                description_text=description,
                posted_at=posted_at,
                raw_id=str(job_id),
            )
        )
    return jobs


FETCHERS = {
    "greenhouse": fetch_greenhouse,
    "lever": fetch_lever,
    "ashby": fetch_ashby,
    "workable": fetch_workable,
    "bamboohr": fetch_bamboohr,
}


def fetch_all_ats(
    boards: AtsBoardsConfig,
    client: httpx.Client | None = None,
    timeout_seconds: float = 20.0,
) -> tuple[list[RawJob], list[str]]:
    """Fetch jobs across all configured ATS boards, isolating per-board errors."""
    all_jobs: list[RawJob] = []
    errors: list[str] = []

    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds, follow_redirects=True)
    try:
        board_groups = [
            ("greenhouse", boards.greenhouse),
            ("lever", boards.lever),
            ("ashby", boards.ashby),
            ("workable", boards.workable),
            ("bamboohr", boards.bamboohr),
        ]
        for provider, slugs in board_groups:
            fetcher = FETCHERS[provider]
            for slug in slugs:
                try:
                    all_jobs.extend(fetcher(active_client, slug))
                except Exception as exc:
                    errors.append(f"{provider}/{slug}: {exc}")
    finally:
        if owns_client:
            active_client.close()

    return all_jobs, errors
