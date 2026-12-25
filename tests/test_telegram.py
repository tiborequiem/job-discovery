"""Unit tests for public Telegram channel (`t.me/s/<channel>`) fetcher."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx

from src.config import TelegramConfig
from src.sources.telegram import (
    extract_outbound_job_urls,
    extract_telegram_company,
    fetch_all_telegram,
    fetch_telegram_channel,
)

SAMPLE_HTML = """
<div class="tgme_widget_message_wrap">
  <div class="tgme_widget_message service_message" data-post="egyptjobs/10">
    <div class="tgme_widget_message_text">Channel pinned a message</div>
  </div>
</div>
<div class="tgme_widget_message_wrap">
  <div class="tgme_widget_message" data-post="egyptjobs/42">
    <div class="tgme_widget_message_bubble">
      <div class="tgme_widget_message_text">
        <b>We're Hiring</b><br/>
        Backend Engineer Intern (Python)<br/>
        Location: Maadi, Cairo, Egypt<br/>
        Apply at <a href="https://example.com/apply">our portal</a>.
      </div>
      <div class="tgme_widget_message_footer">
        <a class="tgme_widget_message_date" href="https://t.me/egyptjobs/42">
          <time datetime="2026-12-16T20:39:00+00:00">20:39</time>
        </a>
      </div>
    </div>
  </div>
</div>
"""


def test_fetch_telegram_channel_parses_posts_skips_service_and_extracts_links() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://t.me/s/egyptjobs"
        return httpx.Response(200, text=SAMPLE_HTML)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = fetch_telegram_channel(client, "@egyptjobs")

    assert len(jobs) == 1
    job = jobs[0]
    assert job.source == "telegram"
    assert job.company == "egyptjobs"
    assert job.canonical_url == "https://t.me/egyptjobs/42"
    assert job.title == "We're Hiring — Backend Engineer Intern (Python)"
    assert job.location == "Maadi, Cairo, Egypt"
    assert "https://example.com/apply" in job.description_text
    assert job.posted_at is not None


def test_fetch_all_telegram_isolates_channel_errors_and_respects_enabled() -> None:
    disabled_jobs, disabled_errs = fetch_all_telegram(
        TelegramConfig(enabled=False, channels=["egyptjobs"])
    )
    assert disabled_jobs == []
    assert disabled_errs == []

    def handler(request: httpx.Request) -> httpx.Response:
        if "broken" in str(request.url):
            return httpx.Response(404, text="Not Found")
        return httpx.Response(200, text=SAMPLE_HTML)

    cfg = TelegramConfig(enabled=True, channels=["broken", "egyptjobs"])
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs, errors = fetch_all_telegram(
            cfg,
            client=client,
            now=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
        )

    assert len(jobs) == 1
    assert len(errors) == 1
    assert "telegram/broken" in errors[0]


def test_fetch_all_telegram_filters_stale_messages() -> None:
    html = """
<div class="tgme_widget_message_wrap">
  <div class="tgme_widget_message" data-post="egyptjobs/10">
    <div class="tgme_widget_message_bubble">
      <div class="tgme_widget_message_text">Old Backend Intern from October</div>
      <div class="tgme_widget_message_footer">
        <a class="tgme_widget_message_date" href="https://t.me/egyptjobs/10">
          <time datetime="2026-10-24T06:23:19+00:00">Oct 24</time>
        </a>
      </div>
    </div>
  </div>
</div>
<div class="tgme_widget_message_wrap">
  <div class="tgme_widget_message" data-post="egyptjobs/20">
    <div class="tgme_widget_message_bubble">
      <div class="tgme_widget_message_text">Fresh Backend Intern from this week</div>
      <div class="tgme_widget_message_footer">
        <a class="tgme_widget_message_date" href="https://t.me/egyptjobs/20">
          <time datetime="2026-12-14T10:00:00+00:00">Dec 14</time>
        </a>
      </div>
    </div>
  </div>
</div>
"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=html)

    cfg = TelegramConfig(enabled=True, channels=["egyptjobs"], max_age_days=7)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs, errors = fetch_all_telegram(
            cfg,
            client=client,
            now=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
        )

    assert errors == []
    assert [j.canonical_url for j in jobs] == ["https://t.me/egyptjobs/20"]


def test_telegram_extracts_outbound_job_urls_and_company() -> None:
    text = (
        "LamdaX is offering a 6-month remote internship program.\n"
        "Links:\n"
        "- https://apply.workable.com/lamdax/j/ABC123/?utm_source=tg\n"
        "- https://wuzzuf.net/ar/internship/xyz-backend-cairo-egypt/\n"
        "- https://docs.google.com/forms/d/123"
    )
    urls = extract_outbound_job_urls(text)
    assert urls == [
        "https://apply.workable.com/lamdax/j/ABC123",
        "https://wuzzuf.net/internship/xyz-backend-cairo-egypt",
    ]
    assert extract_telegram_company(text, urls, "cs_internships") == "lamdax"
    assert (
        extract_telegram_company("Acme Corp is hiring a Python Intern", [], "cs_internships")
        == "Acme Corp"
    )
    assert (
        extract_telegram_company("We are hiring a Python Intern", [], "cs_internships")
        == "cs_internships"
    )
