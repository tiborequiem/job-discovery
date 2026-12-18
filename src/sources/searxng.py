"""Optional SearXNG JSON search fetcher for non-ATS job discovery."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Sequence
from urllib.parse import urlparse

import httpx

from src.config import SearxngConfig
from src.db import compute_dedup_hash, normalize_url
from src.models import RawJob

ALWAYS_BLOCKED_DOMAINS = frozenset({"linkedin.com", "indeed.com"})
_STRIP_SUBDOMAINS = ("www.", "jobs.", "careers.", "apply.", "boards.")


def is_non_listing_url(url: str) -> bool:
    """Return True if URL is an aggregate search/directory page rather than a single job."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower().rstrip("/")

    if host == "wuzzuf.net" or host.endswith(".wuzzuf.net"):
        if path.startswith(("/a/", "/ar/a/", "/search")):
            return True
    if host == "theintern.app" or host.endswith(".theintern.app"):
        if path == "/internships" or path.startswith("/internships/"):
            return True
    if host == "jobs.apple.com" and path.endswith("/search"):
        return True
    return False


def is_blocked_url(url: str, extra_blocked: Sequence[str] = ()) -> bool:
    """Return True if URL belongs to LinkedIn, Indeed, a blocked domain, or a SERP page."""
    host = (urlparse(url.strip()).hostname or "").lower()
    if not host:
        return True
    blocked = set(ALWAYS_BLOCKED_DOMAINS)
    blocked.update(d.strip().lower().lstrip(".") for d in extra_blocked if d.strip())
    if any(host == domain or host.endswith(f".{domain}") for domain in blocked):
        return True
    return is_non_listing_url(url)


def _infer_company_from_url(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    for prefix in _STRIP_SUBDOMAINS:
        if host.startswith(prefix):
            host = host[len(prefix) :]
            break
    parts = [part for part in host.split(".") if part]
    return parts[0] if parts else "unknown"


def _parse_published_date(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except ValueError:
        return None


def fetch_searxng_query(
    client: httpx.Client,
    base_url: str,
    query: str,
    *,
    time_range: str | None = "week",
    max_results: int = 15,
    blocked_domains: Sequence[str] = (),
) -> list[RawJob]:
    """Query a SearXNG JSON endpoint for a single search query."""
    endpoint = f"{base_url.rstrip('/')}/search"
    params: dict[str, str] = {"q": query, "format": "json"}
    if time_range:
        params["time_range"] = time_range

    resp = client.get(endpoint, params=params)
    resp.raise_for_status()
    payload: dict[str, Any] = resp.json()

    jobs: list[RawJob] = []
    for item in payload.get("results", [])[:max_results]:
        raw_url = (item.get("url") or "").strip()
        title = (item.get("title") or "").strip()
        if not raw_url or not title:
            continue
        if is_blocked_url(raw_url, extra_blocked=blocked_domains):
            continue

        norm_url = normalize_url(raw_url)
        if "/internship/" in norm_url.lower() and "intern" not in title.lower():
            title = f"{title} (Internship)"
        company = _infer_company_from_url(norm_url)
        snippet = (item.get("content") or "").strip()
        posted_at = _parse_published_date(item.get("publishedDate"))

        jobs.append(
            RawJob(
                canonical_url=norm_url,
                dedup_hash=compute_dedup_hash(company, title, ""),
                source="searxng",
                company=company,
                title=title,
                location="",
                description_text=snippet,
                posted_at=posted_at,
                raw_id=None,
            )
        )
    return jobs


def fetch_all_searxng(
    cfg: SearxngConfig,
    base_url: str,
    *,
    client: httpx.Client | None = None,
    timeout_seconds: float = 20.0,
) -> tuple[list[RawJob], list[str]]:
    """Fetch candidate job URLs across configured SearXNG queries, isolating errors."""
    if not cfg.enabled or not cfg.queries or not base_url.strip():
        return [], []

    all_jobs: list[RawJob] = []
    seen_urls: set[str] = set()
    errors: list[str] = []

    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds, follow_redirects=True)
    try:
        for query in cfg.queries:
            try:
                results = fetch_searxng_query(
                    active_client,
                    base_url,
                    query,
                    time_range=cfg.time_range,
                    max_results=cfg.max_results_per_query,
                    blocked_domains=cfg.blocked_domains,
                )
                for job in results:
                    if job.canonical_url not in seen_urls:
                        seen_urls.add(job.canonical_url)
                        all_jobs.append(job)
            except Exception as exc:
                errors.append(f"searxng[{query}]: {exc}")
    finally:
        if owns_client:
            active_client.close()

    return all_jobs, errors
