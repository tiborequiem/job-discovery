"""Unit tests for direct Egypt & tech-giant public career portals (`src/sources/portals.py`)."""

from __future__ import annotations

import json

from datetime import UTC, datetime

import httpx
import pytest

from src.config import (
    AmazonPortalConfig,
    EightfoldPortalConfig,
    PortalsConfig,
    TheInternConfig,
    WorkdayPortalConfig,
)
from src.sources.portals import (
    _get_with_backoff,
    _parse_retry_after,
    fetch_all_portals,
    fetch_amazon_portal,
    fetch_eightfold_portal,
    fetch_theintern,
    fetch_workday_portal,
)

THEINTERN_SITEMAP = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://theintern.app/internships/cairo</loc></url>
  <url><loc>https://theintern.app/internship/vac_seen</loc></url>
  <url><loc>https://theintern.app/internship/vac_new</loc></url>
</urlset>
"""

THEINTERN_JOB_HTML = """<!doctype html>
<html>
<head>
<script type="application/ld+json">
{
  "@context": "https://schema.org/",
  "@type": "JobPosting",
  "title": "Backend Engineer",
  "description": "<p>Build Python APIs in Cairo.</p>",
  "datePosted": "2026-12-15T00:00:00+00:00",
  "employmentType": "INTERN",
  "identifier": {"@type": "PropertyValue", "name": "Acme", "value": "vac_new"},
  "hiringOrganization": {"@type": "Organization", "name": "Acme"},
  "jobLocation": {
    "@type": "Place",
    "address": {"@type": "PostalAddress", "addressLocality": "Cairo", "addressCountry": "EG"}
  }
}
</script>
</head>
<body></body>
</html>
"""


def test_fetch_theintern_skips_seen_and_parses_json_ld() -> None:
    fetched_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        fetched_urls.append(url)
        if url.endswith("/sitemap.xml"):
            return httpx.Response(200, text=THEINTERN_SITEMAP)
        if url.endswith("/vac_new"):
            return httpx.Response(200, text=THEINTERN_JOB_HTML)
        return httpx.Response(404)

    cfg = TheInternConfig(enabled=True, sitemap_url="https://theintern.app/sitemap.xml")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = fetch_theintern(
            client,
            cfg,
            is_seen=lambda u: u.endswith("/vac_seen"),
        )

    assert fetched_urls == [
        "https://theintern.app/sitemap.xml",
        "https://theintern.app/internship/vac_new",
    ]
    assert len(jobs) == 1
    job = jobs[0]
    assert job.source == "theintern"
    assert job.company == "Acme"
    assert job.title == "Backend Engineer (Internship)"
    assert job.location == "Cairo, EG"
    assert "Build Python APIs in Cairo." in job.description_text
    assert job.posted_at is not None


def test_fetch_amazon_portal_parses_jobs_and_normalizes_egypt_location() -> None:
    payload = {
        "jobs": [
            {
                "id_icims": "10631742",
                "title": "2027 Software Dev Engineer Intern - Cairo, Egypt",
                "location": "EG, Cairo",
                "posted_date": "December 17, 2026",
                "job_path": "/en/jobs/10631742/2027-software-dev-engineer-intern-cairo-egypt",
                "company_name": "Payfort Egypt LLC",
                "description": "<p>Build distributed systems.</p>",
                "basic_qualifications": "Enrolled in CS.",
                "preferred_qualifications": "Python or Java.",
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/en/search.json"
        return httpx.Response(200, text=json.dumps(payload))

    cfg = AmazonPortalConfig(enabled=True, country_codes=["EGY"], result_limit=50)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = fetch_amazon_portal(client, cfg)

    assert len(jobs) == 1
    job = jobs[0]
    assert job.source == "amazon"
    assert job.company == "Amazon (Payfort Egypt LLC)"
    assert job.location == "EG, Cairo, Egypt"
    assert job.canonical_url == (
        "https://www.amazon.jobs/en/jobs/10631742/2027-software-dev-engineer-intern-cairo-egypt"
    )
    assert "Build distributed systems." in job.description_text
    assert "Enrolled in CS." in job.description_text
    assert job.posted_at is not None and job.posted_at.year == 2026


def test_fetch_eightfold_portal_enriches_only_matching_jobs() -> None:
    detail_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/pcsx/search":
            return httpx.Response(
                200,
                json={
                    "status": 200,
                    "data": {
                        "positions": [
                            {
                                "id": 101,
                                "name": "VOIS EG Work Experience Programme 2027 - AI",
                                "locations": ["Cairo, Egypt"],
                                "positionUrl": "/careers/job/101",
                                "postedTs": 1797457781,
                            },
                            {
                                "id": 102,
                                "name": "Senior Principal Architect",
                                "locations": ["Cairo, Egypt"],
                                "positionUrl": "/careers/job/102",
                                "postedTs": 1797457781,
                            },
                        ]
                    },
                },
            )
        if request.url.path == "/api/pcsx/position_details":
            detail_calls.append(request.url.params["position_id"])
            return httpx.Response(
                200,
                json={
                    "status": 200,
                    "data": {"jobDescription": "<p>AI internship in Cairo.</p>"},
                },
            )
        return httpx.Response(404)

    cfg = EightfoldPortalConfig(
        name="Vodafone",
        base_url="https://jobs.vodafone.com",
        domain="vodafone.com",
        queries=["intern"],
        location="Egypt",
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = fetch_eightfold_portal(
            client,
            cfg,
            should_enrich=lambda j: "intern" in j.title.lower(),
        )

    assert detail_calls == ["101"]
    assert len(jobs) == 2
    assert jobs[0].title == "VOIS EG Work Experience Programme 2027 - AI (Internship)"
    assert jobs[0].description_text == "AI internship in Cairo."
    assert jobs[1].description_text == ""


def test_fetch_all_portals_isolates_errors_and_respects_enabled() -> None:
    disabled_jobs, disabled_errs = fetch_all_portals(PortalsConfig(enabled=False))
    assert disabled_jobs == []
    assert disabled_errs == []

    def handler(request: httpx.Request) -> httpx.Response:
        if "amazon.jobs" in str(request.url):
            return httpx.Response(500, text="Server error")
        return httpx.Response(
            200,
            json={
                "status": 200,
                "data": {
                    "positions": [
                        {
                            "id": 77,
                            "name": "Software Engineer Intern",
                            "locations": ["Egypt"],
                            "positionUrl": "/careers/job/77",
                        }
                    ]
                },
            },
        )

    cfg = PortalsConfig(
        enabled=True,
        amazon=AmazonPortalConfig(enabled=True),
        eightfold=[
            EightfoldPortalConfig(
                name="Microsoft",
                base_url="https://apply.careers.microsoft.com",
                domain="microsoft.com",
                queries=["intern"],
            )
        ],
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs, errors = fetch_all_portals(cfg, client=client, should_enrich=lambda _: False)

    assert len(jobs) == 1
    assert jobs[0].company == "Microsoft"
    assert len(errors) == 1
    assert "portal/amazon" in errors[0]


def test_fetch_workday_portal_paginates_and_enriches_matching_jobs() -> None:
    detail_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/wday/cxs/valeo/valeo_jobs/jobs":
            body = json.loads(request.content.decode("utf-8"))
            if body["offset"] == 0:
                return httpx.Response(
                    200,
                    json={
                        "total": 2,
                        "jobPostings": [
                            {
                                "title": "Embedded Software Intern",
                                "externalPath": "/job/Cairo/Embedded-Intern_REQ1",
                                "locationsText": "Cairo",
                                "postedOn": "Posted 3 Days Ago",
                                "bulletFields": ["REQ1"],
                            }
                        ],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "total": 2,
                    "jobPostings": [
                        {
                            "title": "Senior Principal Architect",
                            "externalPath": "/job/Cairo/Senior_REQ2",
                            "locationsText": "Cairo",
                            "postedOn": "Posted 30+ Days Ago",
                            "bulletFields": ["REQ2"],
                        }
                    ],
                },
            )
        if request.url.path == "/wday/cxs/valeo/valeo_jobs/job/Cairo/Embedded-Intern_REQ1":
            detail_calls.append(request.url.path)
            return httpx.Response(
                200,
                json={
                    "jobPostingInfo": {
                        "jobDescription": "<p>Embedded C and Python internship.</p>",
                        "externalUrl": "https://valeo.wd3.myworkdayjobs.com/valeo_jobs/job/Cairo/Embedded-Intern_REQ1",
                        "startDate": "2026-12-15",
                    }
                },
            )
        return httpx.Response(404)

    cfg = WorkdayPortalConfig(
        name="Valeo",
        base_url="https://valeo.wd3.myworkdayjobs.com",
        tenant="valeo",
        site_id="valeo_jobs",
        search_texts=["Cairo"],
        limit=1,
    )
    now = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = fetch_workday_portal(
            client,
            cfg,
            should_enrich=lambda j: "intern" in j.title.lower(),
            now=now,
        )

    assert detail_calls == ["/wday/cxs/valeo/valeo_jobs/job/Cairo/Embedded-Intern_REQ1"]
    assert len(jobs) == 2
    assert jobs[0].source == "workday"
    assert jobs[0].company == "Valeo"
    assert jobs[0].description_text == "Embedded C and Python internship."
    assert jobs[0].posted_at == datetime(2026, 12, 15, 0, 0, tzinfo=UTC)
    assert jobs[1].description_text == ""
    assert jobs[1].posted_at == datetime(2026, 11, 18, 12, 0, tzinfo=UTC)


def test_parse_retry_after_and_get_with_backoff() -> None:
    assert _parse_retry_after(None) is None
    assert _parse_retry_after("7.5") == 7.5
    assert _parse_retry_after("not-a-date") is None

    attempts = 0
    slept: list[float] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "4"})
        if attempts == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        resp = _get_with_backoff(
            client,
            "https://apply.careers.microsoft.com/api/pcsx/search",
            max_retries=3,
            base_delay=2.0,
            sleep_fn=slept.append,
        )
    assert resp.status_code == 200
    assert attempts == 3
    assert slept[0] == 4.0
    assert slept[1] >= 4.0

    # Exhausting retries raises HTTPStatusError
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(429))) as client:
        with pytest.raises(httpx.HTTPStatusError):
            _get_with_backoff(
                client,
                "https://apply.careers.microsoft.com/api/pcsx/search",
                max_retries=1,
                sleep_fn=lambda _s: None,
            )


def test_fetch_eightfold_paces_between_queries() -> None:
    sleeps: list[float] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "3"})
        return httpx.Response(200, json={"data": {"positions": []}})

    cfg = EightfoldPortalConfig(
        name="Microsoft",
        base_url="https://apply.careers.microsoft.com",
        domain="microsoft.com",
        queries=["intern", "software"],
        location="Egypt",
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = fetch_eightfold_portal(
            client,
            cfg,
            sleep_fn=sleeps.append,
            query_delay_range=(1.5, 3.0),
        )
    assert jobs == []
    assert calls == 3
    assert sleeps[0] == 3.0  # Retry-After from first 429
    assert 1.5 <= sleeps[1] <= 3.0  # Pacing gap before second query


def test_fetch_workday_skips_redirect_and_non_json_responses() -> None:
    cfg = WorkdayPortalConfig(
        name="Valeo",
        base_url="https://valeo.wd3.myworkdayjobs.com",
        tenant="valeo",
        site_id="valeo_jobs",
        search_texts=["Cairo"],
    )

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(302, headers={"location": "https://valeo.com/maintenance"})
        )
    ) as client:
        assert fetch_workday_portal(client, cfg) == []

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, text="<html>maintenance</html>", headers={"content-type": "text/html"})
        )
    ) as client:
        assert fetch_workday_portal(client, cfg) == []
