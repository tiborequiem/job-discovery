"""Unit tests for Greenhouse, Lever, and Ashby ATS JSON fetchers."""

from __future__ import annotations

import json

import httpx

from src.config import AtsBoardsConfig
from src.sources.ats import (
    fetch_all_ats,
    fetch_ashby,
    fetch_bamboohr,
    fetch_greenhouse,
    fetch_lever,
    fetch_workable,
)


def test_fetch_greenhouse_parses_jobs() -> None:
    payload = {
        "jobs": [
            {
                "id": 42,
                "title": "Backend Engineer",
                "absolute_url": "https://boards.greenhouse.io/acme/jobs/42?gh_src=feed",
                "location": {"name": "Remote - EU"},
                "content": "<p>Build <strong>reliable</strong> APIs.</p>",
                "updated_at": "2026-12-15T09:30:00Z",
            }
        ]
    }
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json=payload)
    )
    with httpx.Client(transport=transport) as client:
        jobs = fetch_greenhouse(client, "acme")

    assert len(jobs) == 1
    assert jobs[0].source == "greenhouse"
    assert jobs[0].canonical_url == "https://boards.greenhouse.io/acme/jobs/42"
    assert jobs[0].location == "Remote - EU"
    assert "Build reliable APIs." in jobs[0].description_text
    assert jobs[0].posted_at is not None


def test_fetch_lever_parses_jobs() -> None:
    payload = [
        {
            "id": "lev-1",
            "text": "Platform Engineer",
            "hostedUrl": "https://jobs.lever.co/acme/lev-1?lever-source=board",
            "categories": {"location": "London, UK"},
            "descriptionPlain": "Own our Kubernetes platform.",
            "lists": [{"text": "Requirements", "content": "<li>Python</li><li>Go</li>"}],
            "createdAt": 1765792800000,
        }
    ]
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json=payload)
    )
    with httpx.Client(transport=transport) as client:
        jobs = fetch_lever(client, "acme")

    assert len(jobs) == 1
    assert jobs[0].source == "lever"
    assert jobs[0].canonical_url == "https://jobs.lever.co/acme/lev-1"
    assert jobs[0].location == "London, UK"
    assert "Requirements" in jobs[0].description_text
    assert "Python" in jobs[0].description_text


def test_fetch_ashby_parses_jobs() -> None:
    payload = {
        "jobs": [
            {
                "id": "ash-9",
                "title": "Systems Engineer",
                "jobUrl": "https://jobs.ashbyhq.com/acme/ash-9?utm_source=x",
                "location": "",
                "isRemote": True,
                "descriptionPlain": "Distributed storage in Rust and Python.",
                "publishedAt": "2026-12-14T12:00:00Z",
            }
        ]
    }
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json=payload)
    )
    with httpx.Client(transport=transport) as client:
        jobs = fetch_ashby(client, "acme")

    assert len(jobs) == 1
    assert jobs[0].source == "ashby"
    assert jobs[0].canonical_url == "https://jobs.ashbyhq.com/acme/ash-9"
    assert jobs[0].location == "Remote"


def test_fetch_workable_merges_locations_and_parses_html() -> None:
    payload = {
        "jobs": [
            {
                "title": "Backend Engineer",
                "shortcode": "WK123",
                "employment_type": "Internship",
                "telecommuting": True,
                "url": "https://apply.workable.com/j/WK123?utm_source=x",
                "published_on": "2026-12-10",
                "country": "Egypt",
                "city": "Cairo",
                "locations": [{"city": "Cairo", "region": None, "country": "Egypt", "hidden": False}],
                "description": "<p>Build <strong>Python</strong> APIs.</p>",
            },
            {
                "title": "Backend Engineer",
                "shortcode": "WK123",
                "employment_type": "Internship",
                "telecommuting": True,
                "url": "https://apply.workable.com/j/WK123",
                "published_on": "2026-12-10",
                "country": "Saudi Arabia",
                "city": "Riyadh",
                "locations": [{"city": "Riyadh", "region": None, "country": "Saudi Arabia", "hidden": False}],
                "description": "<p>Build <strong>Python</strong> APIs.</p>",
            },
        ]
    }
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
    with httpx.Client(transport=transport) as client:
        jobs = fetch_workable(client, "acme")

    assert len(jobs) == 1
    assert jobs[0].source == "workable"
    assert jobs[0].canonical_url == "https://apply.workable.com/j/WK123"
    assert jobs[0].title == "Backend Engineer (Internship)"
    assert jobs[0].location == "Remote; Cairo, Egypt; Riyadh, Saudi Arabia"
    assert "Build Python APIs." in jobs[0].description_text
    assert jobs[0].raw_id == "WK123"


def test_fetch_all_ats_isolates_board_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "broken" in str(request.url):
            return httpx.Response(404, text="Not Found")
        return httpx.Response(
            200,
            content=json.dumps(
                {
                    "jobs": [
                        {
                            "id": 1,
                            "title": "Software Engineer",
                            "jobUrl": "https://jobs.ashbyhq.com/good/1",
                            "location": "Remote",
                            "descriptionPlain": "Hello",
                        }
                    ]
                }
            ),
        )

    boards = AtsBoardsConfig(greenhouse=["broken"], ashby=["good"])
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs, errors = fetch_all_ats(boards, client=client)

    assert len(jobs) == 1
    assert jobs[0].company == "good"
    assert len(errors) == 1
    assert "greenhouse/broken" in errors[0]


def test_fetch_bamboohr_parses_list_and_detail() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/careers/list":
            return httpx.Response(
                200,
                json={
                    "result": [
                        {
                            "id": "124",
                            "jobOpeningName": "Backend Engineer Intern",
                            "location": {"city": None, "state": None},
                            "atsLocation": {"city": "Cairo", "country": "Egypt"},
                            "locationType": "1",
                        }
                    ]
                },
            )
        if request.url.path == "/careers/124/detail":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "jobOpening": {
                            "jobOpeningShareUrl": "https://instabug.bamboohr.com/careers/124",
                            "description": "<p>Build <strong>API</strong> services.</p>",
                            "datePosted": "2026-12-10",
                        }
                    }
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = fetch_bamboohr(client, "instabug")

    assert len(jobs) == 1
    job = jobs[0]
    assert job.source == "bamboohr"
    assert job.company == "instabug"
    assert job.canonical_url == "https://instabug.bamboohr.com/careers/124"
    assert job.location == "Remote; Cairo, Egypt"
    assert "Build API services." in job.description_text
    assert job.posted_at is not None and job.posted_at.year == 2026
