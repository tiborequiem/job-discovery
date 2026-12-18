"""Unit tests for Firecrawl `/scrape` extractor (`src/sources/scraper.py`)."""

from __future__ import annotations

import asyncio
import json

import httpx

from src.db import compute_dedup_hash
from src.models import RawJob
from src.sources.scraper import MAX_SCRAPER_CONCURRENCY, scrape_jobs, scrape_jobs_async


def _make_job(url: str, title: str = "Backend Engineer") -> RawJob:
    return RawJob(
        canonical_url=url,
        dedup_hash=compute_dedup_hash("acme", title, ""),
        source="searxng",
        company="acme",
        title=title,
        location="",
        description_text="short snippet",
    )


def test_scrape_jobs_calls_firecrawl_scrape_and_caps_concurrency() -> None:
    in_flight = 0
    max_in_flight = 0
    seen_payloads: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        assert request.method == "POST"
        assert str(request.url) == "http://localhost:3002/v1/scrape"
        assert request.headers.get("authorization") == "Bearer fc-key"

        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        assert body["formats"] == ["markdown"]
        assert body["onlyMainContent"] is True

        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1

        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {"markdown": f"# {body['url']}\nFull job description markdown."},
            },
        )

    jobs = [_make_job(f"https://careers.acme.com/jobs/{i}") for i in range(6)]

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await scrape_jobs_async(
                jobs,
                firecrawl_base_url="http://localhost:3002/v1",
                firecrawl_api_key="fc-key",
                concurrency=10,  # intentionally above cap to verify clamping to 3
                client=client,
            )

    scraped, failures = asyncio.run(_run())
    assert failures == []
    assert len(scraped) == 6
    assert max_in_flight <= MAX_SCRAPER_CONCURRENCY
    assert all("Full job description markdown." in j.description_text for j in scraped)
    assert len(seen_payloads) == 6


def test_scrape_jobs_refuses_blocked_domains_and_isolates_failures() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["url"].endswith("/fail"):
            return httpx.Response(500, text="Internal error")
        return httpx.Response(200, json={"markdown": "Clean markdown content"})

    jobs = [
        _make_job("https://www.linkedin.com/jobs/view/1"),
        _make_job("https://careers.acme.com/jobs/fail"),
        _make_job("https://careers.acme.com/jobs/ok"),
    ]

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await scrape_jobs_async(
                jobs,
                firecrawl_base_url="http://localhost:3002/v1",
                client=client,
            )

    scraped, failures = asyncio.run(_run())
    assert len(scraped) == 1
    assert scraped[0].canonical_url == "https://careers.acme.com/jobs/ok"
    assert scraped[0].description_text == "Clean markdown content"
    assert len(failures) == 2
    failed_urls = {job.canonical_url for job, _ in failures}
    assert failed_urls == {
        "https://www.linkedin.com/jobs/view/1",
        "https://careers.acme.com/jobs/fail",
    }


def test_scrape_jobs_empty_list_is_noop() -> None:
    scraped, failures = scrape_jobs([], firecrawl_base_url="http://localhost:3002/v1")
    assert scraped == []
    assert failures == []


def test_scrape_jobs_owns_client_uses_aclose_and_retries_429(monkeypatch) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, json={"retry_after_seconds": 1})
        return httpx.Response(200, json={"data": {"markdown": "Rendered SPA content"}})

    async def fast_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("src.sources.scraper.asyncio.sleep", fast_sleep)

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "src.sources.scraper.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler), **kwargs),
    )

    scraped, failures = scrape_jobs(
        [_make_job("https://parlex.ai/careers/intern-backend")],
        firecrawl_base_url="https://api.firecrawl.dev/v2",
        firecrawl_api_key="fc-test",
    )
    assert failures == []
    assert len(scraped) == 1
    assert scraped[0].description_text == "Rendered SPA content"
    assert calls == 2
