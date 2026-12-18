"""Firecrawl `/scrape` Markdown extractor for unseen, pre-filtered non-ATS URLs."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Sequence

import httpx

from src.models import RawJob
from src.sources.searxng import is_blocked_url

logger = logging.getLogger(__name__)

MAX_SCRAPER_CONCURRENCY = 3
MAX_RATE_LIMIT_RETRIES = 2


def _parse_retry_after(resp: httpx.Response) -> float:
    header_val = resp.headers.get("retry-after")
    if header_val:
        try:
            return max(1.0, min(float(header_val), 65.0))
        except ValueError:
            pass
    try:
        data = resp.json()
        if isinstance(data, dict) and data.get("retry_after_seconds") is not None:
            return max(1.0, min(float(data["retry_after_seconds"]) + 1.0, 65.0))
    except Exception:
        pass
    return 15.0


def _extract_markdown(payload: dict[str, Any]) -> str:
    if payload.get("success") is False:
        err = payload.get("error") or "Firecrawl /scrape returned success=false"
        raise ValueError(str(err))

    data = payload.get("data")
    if isinstance(data, dict) and isinstance(data.get("markdown"), str):
        markdown = data["markdown"].strip()
    elif isinstance(payload.get("markdown"), str):
        markdown = payload["markdown"].strip()
    else:
        markdown = ""

    if not markdown:
        raise ValueError("Firecrawl /scrape returned empty markdown")
    return markdown


async def scrape_job_markdown(
    client: httpx.AsyncClient,
    job: RawJob,
    *,
    firecrawl_base_url: str,
    firecrawl_api_key: str = "",
    blocked_domains: Sequence[str] = (),
) -> RawJob:
    """Fetch clean Markdown for a single job URL via Firecrawl `/scrape`."""
    if is_blocked_url(job.canonical_url, extra_blocked=blocked_domains):
        raise ValueError(f"Blocked domain refused by scraper: {job.canonical_url}")

    base = firecrawl_base_url.strip().rstrip("/")
    if not base:
        raise ValueError("FIRECRAWL_BASE_URL must be configured for non-ATS scraping")

    endpoint = f"{base}/scrape"
    headers = {"Content-Type": "application/json"}
    if firecrawl_api_key.strip():
        headers["Authorization"] = f"Bearer {firecrawl_api_key.strip()}"

    body = {
        "url": job.canonical_url,
        "formats": ["markdown"],
        "onlyMainContent": True,
    }
    resp: httpx.Response | None = None
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        resp = await client.post(endpoint, json=body, headers=headers)
        if resp.status_code == 429 and attempt < MAX_RATE_LIMIT_RETRIES:
            delay = _parse_retry_after(resp)
            logger.warning(
                "Firecrawl rate limit (429) for %s; sleeping %.1fs before retry %d/%d",
                job.canonical_url,
                delay,
                attempt + 1,
                MAX_RATE_LIMIT_RETRIES,
            )
            await asyncio.sleep(delay)
            continue
        break
    assert resp is not None
    resp.raise_for_status()
    markdown = _extract_markdown(resp.json())
    return job.model_copy(update={"description_text": markdown})


async def scrape_jobs_async(
    jobs: Sequence[RawJob],
    *,
    firecrawl_base_url: str,
    firecrawl_api_key: str = "",
    concurrency: int = MAX_SCRAPER_CONCURRENCY,
    timeout_seconds: float = 20.0,
    blocked_domains: Sequence[str] = (),
    client: httpx.AsyncClient | None = None,
) -> tuple[list[RawJob], list[tuple[RawJob, str]]]:
    """Scrape multiple non-ATS job URLs concurrently (strictly capped at 3)."""
    if not jobs:
        return [], []

    effective_concurrency = max(1, min(concurrency, MAX_SCRAPER_CONCURRENCY))
    semaphore = asyncio.Semaphore(effective_concurrency)

    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=True)

    async def _run_one(job: RawJob) -> tuple[RawJob, str | None]:
        async with semaphore:
            try:
                updated = await scrape_job_markdown(
                    active_client,
                    job,
                    firecrawl_base_url=firecrawl_base_url,
                    firecrawl_api_key=firecrawl_api_key,
                    blocked_domains=blocked_domains,
                )
                return updated, None
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                logger.warning("Firecrawl scrape failed for %s: %s", job.canonical_url, err_msg)
                return job, err_msg

    try:
        outcomes = await asyncio.gather(*(_run_one(job) for job in jobs))
    finally:
        if owns_client:
            await active_client.aclose()

    scraped: list[RawJob] = []
    failures: list[tuple[RawJob, str]] = []
    for job, err in outcomes:
        if err is None:
            scraped.append(job)
        else:
            failures.append((job, err))
    return scraped, failures


def scrape_jobs(
    jobs: Sequence[RawJob],
    *,
    firecrawl_base_url: str,
    firecrawl_api_key: str = "",
    concurrency: int = MAX_SCRAPER_CONCURRENCY,
    timeout_seconds: float = 20.0,
    blocked_domains: Sequence[str] = (),
    client: httpx.AsyncClient | None = None,
) -> tuple[list[RawJob], list[tuple[RawJob, str]]]:
    """Synchronous entrypoint for scraping non-ATS URLs via Firecrawl `/scrape`."""
    if not jobs:
        return [], []
    return asyncio.run(
        scrape_jobs_async(
            jobs,
            firecrawl_base_url=firecrawl_base_url,
            firecrawl_api_key=firecrawl_api_key,
            concurrency=concurrency,
            timeout_seconds=timeout_seconds,
            blocked_domains=blocked_domains,
            client=client,
        )
    )
