"""Unit tests for SearXNG JSON discovery (`src/sources/searxng.py`)."""

from __future__ import annotations

import json

import httpx

from src.config import SearxngConfig
from src.sources.searxng import (
    fetch_all_searxng,
    fetch_searxng_query,
    infer_company,
    is_blocked_url,
    is_non_listing_url,
)


def test_is_blocked_url() -> None:
    assert is_blocked_url("https://www.linkedin.com/jobs/view/123")
    assert is_blocked_url("https://de.indeed.com/viewjob?jk=abc")
    assert is_blocked_url("https://glassdoor.com/job/1", extra_blocked=["glassdoor.com"])
    assert not is_blocked_url("https://careers.acme.com/jobs/backend")


def test_fetch_searxng_query_filters_blocked_domains_and_normalizes_urls() -> None:
    payload = {
        "results": [
            {
                "url": "https://www.linkedin.com/jobs/view/999",
                "title": "Backend Engineer",
                "content": "Should be blocked",
            },
            {
                "url": "https://uk.indeed.com/viewjob?jk=123",
                "title": "Platform Engineer",
                "content": "Should also be blocked",
            },
            {
                "url": "https://jobs.acme.com/roles/backend/?utm_source=searxng#top",
                "title": "Senior Backend Engineer",
                "content": "Build Python APIs.",
                "publishedDate": "2026-12-15T12:00:00Z",
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/search"
        assert request.url.params["format"] == "json"
        assert request.url.params["q"] == '"Backend Engineer" remote'
        return httpx.Response(200, text=json.dumps(payload))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = fetch_searxng_query(
            client,
            "http://localhost:8080/",
            '"Backend Engineer" remote',
        )

    assert len(jobs) == 1
    assert jobs[0].source == "searxng"
    assert jobs[0].canonical_url == "https://jobs.acme.com/roles/backend"
    assert jobs[0].company == "acme"
    assert jobs[0].title == "Senior Backend Engineer"
    assert jobs[0].description_text == "Build Python APIs."


def test_fetch_all_searxng_deduplicates_and_isolates_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        query = request.url.params["q"]
        if query == "bad-query":
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "url": "https://careers.beta.io/backend",
                        "title": "Backend Engineer",
                        "content": "Remote Python",
                    }
                ]
            },
        )

    cfg = SearxngConfig(
        enabled=True,
        queries=["q1", "bad-query", "q2"],
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs, errors = fetch_all_searxng(cfg, "http://localhost:8080", client=client)

    assert len(jobs) == 1
    assert jobs[0].canonical_url == "https://careers.beta.io/backend"
    assert len(errors) == 1
    assert "bad-query" in errors[0]


def test_fetch_all_searxng_disabled_returns_empty() -> None:
    cfg = SearxngConfig(enabled=False, queries=["backend"])
    jobs, errors = fetch_all_searxng(cfg, "http://localhost:8080")
    assert jobs == []
    assert errors == []


def test_searxng_filters_non_listing_pages_and_marks_internship_urls() -> None:
    assert is_non_listing_url("https://wuzzuf.net/ar/a/Backend-Intern-Jobs-in-Cairo")
    assert is_non_listing_url("https://wuzzuf.net/a/Backend-Intern-Jobs-in-Egypt")
    assert is_non_listing_url("https://theintern.app/internships/cairo")
    assert is_non_listing_url("https://jobs.apple.com/en-eg/search?team=internships")
    assert is_non_listing_url("https://www.blink22.com/careers")
    assert is_non_listing_url("https://centrocdx.zohorecruit.com/jobs/Careers")
    assert is_non_listing_url("https://apply.workable.com/esr-group/j/123/application")
    assert not is_non_listing_url("https://wuzzuf.net/internship/abc-backend-cairo-egypt")
    assert not is_non_listing_url("https://apply.workable.com/lamdax/j/ABC123")

    payload = {
        "results": [
            {
                "url": "https://wuzzuf.net/ar/a/Backend-Intern-Jobs-in-Cairo",
                "title": "backend-intern Jobs in Cairo",
                "content": "SERP aggregate page",
            },
            {
                "url": "https://wuzzuf.net/internship/abc123-backend-developer-cairo-egypt",
                "title": "Backend Developer at Reservya | Wuzzuf",
                "content": "Internship posting",
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = fetch_searxng_query(client, "http://localhost:8080", "wuzzuf")

    assert len(jobs) == 1
    assert jobs[0].canonical_url == "https://wuzzuf.net/internship/abc123-backend-developer-cairo-egypt"
    assert jobs[0].company == "Reservya"
    assert jobs[0].title == "Backend Developer at Reservya | Wuzzuf (Internship)"


def test_infer_company_from_ats_slugs_and_titles() -> None:
    assert infer_company("https://jobs.ashbyhq.com/yottalabs/abc-123", "ML Intern") == "yottalabs"
    assert infer_company("https://apply.workable.com/lamdax/j/XYZ", "Intern") == "lamdax"
    assert (
        infer_company(
            "https://wuzzuf.net/internship/xyz-ai-intern",
            "AI Engineer Intern at Exab | Nasr City, Cairo on Wuzzuf",
        )
        == "Exab"
    )
    assert (
        infer_company(
            "https://example.com/job/1",
            "Research Engineer Intern @ Yotta Labs - Jobs",
        )
        == "Yotta Labs"
    )
    assert (
        infer_company(
            "https://parlex.ai/careers/ml",
            "ML Intern — Careers at Parlex AI",
        )
        == "Parlex AI"
    )
