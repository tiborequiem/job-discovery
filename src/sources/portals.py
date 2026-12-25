"""Direct public career portal fetchers (TheIntern.app, Amazon Jobs, Eightfold AI)."""

from __future__ import annotations

import json
import logging
import random
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from src.config import (
    AmazonPortalConfig,
    EightfoldPortalConfig,
    PortalsConfig,
    TheInternConfig,
    WorkdayPortalConfig,
)
from src.db import compute_dedup_hash, normalize_url
from src.models import RawJob
from src.sources.ats import html_to_text

logger = logging.getLogger(__name__)

_LOC_RE = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>", re.IGNORECASE)
_LD_JSON_RE = re.compile(
    r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
    re.IGNORECASE | re.DOTALL,
)
_WORKDAY_DAYS_RE = re.compile(r"posted\s+(\d+)\+?\s+days?\s+ago", re.IGNORECASE)


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except ValueError:
        return None


def _parse_epoch_seconds(value: int | float | None) -> datetime | None:
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(float(value), tz=UTC)
    except (ValueError, TypeError, OverflowError):
        return None


def _parse_retry_after(value: str | None) -> float | None:
    """Parse HTTP `Retry-After` header (seconds or HTTP-date) into delay seconds."""
    if not value:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        return max(0.0, float(cleaned))
    except ValueError:
        try:
            dt = parsedate_to_datetime(cleaned)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return max(0.0, (dt - datetime.now(UTC)).total_seconds())
        except Exception:
            return None


def _get_with_backoff(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    max_retries: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """Perform an HTTP GET retrying 429/503 with `Retry-After` + jittered exponential backoff."""
    for attempt in range(max_retries + 1):
        resp = client.get(url, params=params)
        if resp.status_code not in (429, 503):
            resp.raise_for_status()
            return resp
        if attempt == max_retries:
            resp.raise_for_status()

        retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
        backoff = min(max_delay, base_delay * (2**attempt)) + random.uniform(0.2, 1.0)
        wait_for = min(max_delay, retry_after) if retry_after is not None else backoff
        sleep_fn(wait_for)
    raise AssertionError("Unreachable")  # pragma: no cover


def _parse_amazon_date(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    cleaned = value.strip()
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return _parse_iso_datetime(cleaned)


def _extract_jobposting_ld_json(html_text: str) -> dict[str, Any] | None:
    for raw_block in _LD_JSON_RE.findall(html_text):
        try:
            parsed = json.loads(raw_block.strip())
        except json.JSONDecodeError:
            continue
        candidates = parsed if isinstance(parsed, list) else [parsed]
        for obj in candidates:
            if not isinstance(obj, dict):
                continue
            if obj.get("@type") == "JobPosting":
                return obj
            graph = obj.get("@graph")
            if isinstance(graph, list):
                for node in graph:
                    if isinstance(node, dict) and node.get("@type") == "JobPosting":
                        return node
    return None


def _format_ld_location(job_loc: Any) -> str:
    entries = job_loc if isinstance(job_loc, list) else [job_loc]
    labels: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        addr = entry.get("address")
        if isinstance(addr, dict):
            parts = [
                str(addr.get(k) or "").strip()
                for k in ("addressLocality", "addressRegion", "addressCountry")
            ]
            label = ", ".join(p for p in parts if p)
            if label and label not in labels:
                labels.append(label)
        elif isinstance(entry.get("name"), str) and entry["name"].strip():
            labels.append(entry["name"].strip())
    return "; ".join(labels)


def fetch_theintern(
    client: httpx.Client,
    cfg: TheInternConfig,
    *,
    is_seen: Callable[[str], bool] | None = None,
) -> list[RawJob]:
    """Fetch individual internship postings from TheIntern.app via sitemap + JSON-LD."""
    resp = client.get(cfg.sitemap_url)
    resp.raise_for_status()

    urls: list[str] = []
    seen_in_sitemap: set[str] = set()
    for raw_url in _LOC_RE.findall(resp.text):
        if "/internship/" not in raw_url:
            continue
        norm = normalize_url(raw_url)
        if norm in seen_in_sitemap:
            continue
        seen_in_sitemap.add(norm)
        urls.append(norm)
        if len(urls) >= cfg.max_urls:
            break

    jobs: list[RawJob] = []
    for url in urls:
        if is_seen is not None and is_seen(url):
            continue
        page = client.get(url)
        page.raise_for_status()
        ld = _extract_jobposting_ld_json(page.text)
        if not ld:
            continue

        title = str(ld.get("title") or "").strip()
        if not title:
            continue
        if ld.get("employmentType") == "INTERN" and "intern" not in title.lower():
            title = f"{title} (Internship)"

        org = ld.get("hiringOrganization") or {}
        company = str(org.get("name") or "theintern").strip() if isinstance(org, dict) else "theintern"
        location = _format_ld_location(ld.get("jobLocation"))
        description = html_to_text(str(ld.get("description") or ""))
        posted_at = _parse_iso_datetime(ld.get("datePosted"))

        ident = ld.get("identifier") or {}
        raw_id = str(ident.get("value") or "") if isinstance(ident, dict) else ""

        jobs.append(
            RawJob(
                canonical_url=url,
                dedup_hash=compute_dedup_hash(company, title, location),
                source="theintern",
                company=company,
                title=title,
                location=location,
                description_text=description,
                posted_at=posted_at,
                raw_id=raw_id or None,
            )
        )
    return jobs


def fetch_amazon_portal(
    client: httpx.Client,
    cfg: AmazonPortalConfig,
) -> list[RawJob]:
    """Fetch public jobs from Amazon Jobs (`www.amazon.jobs/en/search.json`)."""
    jobs: list[RawJob] = []
    seen_urls: set[str] = set()

    for country_code in cfg.country_codes:
        params: list[tuple[str, str]] = [
            ("normalized_country_code[]", country_code),
            ("result_limit", str(cfg.result_limit)),
        ]
        if cfg.query.strip():
            params.append(("base_query", cfg.query.strip()))

        resp = client.get("https://www.amazon.jobs/en/search.json", params=params)
        resp.raise_for_status()
        payload: dict[str, Any] = resp.json()

        for item in payload.get("jobs", []):
            title = str(item.get("title") or "").strip()
            job_path = str(item.get("job_path") or "").strip()
            raw_url = (
                f"https://www.amazon.jobs{job_path}"
                if job_path.startswith("/")
                else str(item.get("url_next_step") or "").strip()
            )
            if not title or not raw_url:
                continue

            norm_url = normalize_url(raw_url)
            if norm_url in seen_urls:
                continue
            seen_urls.add(norm_url)

            location = str(item.get("location") or "").strip()
            if country_code.upper() == "EGY" and "egypt" not in location.lower():
                location = f"{location}, Egypt" if location else "Egypt"

            sub_company = str(item.get("company_name") or "").strip()
            if not sub_company or "amazon" in sub_company.lower():
                company = sub_company or "Amazon"
            else:
                company = f"Amazon ({sub_company})"

            parts = [
                html_to_text(str(item.get(field) or ""))
                for field in ("description", "basic_qualifications", "preferred_qualifications")
            ]
            description = "\n\n".join(p for p in parts if p)

            jobs.append(
                RawJob(
                    canonical_url=norm_url,
                    dedup_hash=compute_dedup_hash(company, title, location),
                    source="amazon",
                    company=company,
                    title=title,
                    location=location,
                    description_text=description,
                    posted_at=_parse_amazon_date(item.get("posted_date")),
                    raw_id=str(item.get("id_icims") or "") or None,
                )
            )
    return jobs


def fetch_eightfold_portal(
    client: httpx.Client,
    cfg: EightfoldPortalConfig,
    *,
    should_enrich: Callable[[RawJob], bool] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    query_delay_range: tuple[float, float] = (1.5, 3.0),
) -> list[RawJob]:
    """Fetch public jobs from an Eightfold AI career portal (`api/pcsx/search`)."""
    base = cfg.base_url.rstrip("/")
    search_url = f"{base}/api/pcsx/search"
    details_url = f"{base}/api/pcsx/position_details"

    jobs: list[RawJob] = []
    seen_urls: set[str] = set()
    queries = cfg.queries or [""]

    for idx, query in enumerate(queries):
        if idx > 0 and query_delay_range[1] > 0:
            sleep_fn(random.uniform(*query_delay_range))

        params: dict[str, Any] = {
            "domain": cfg.domain,
            "query": query,
            "start": 0,
            "num": cfg.limit,
        }
        if cfg.location.strip():
            params["location"] = cfg.location.strip()

        resp = _get_with_backoff(client, search_url, params=params, sleep_fn=sleep_fn)
        payload: dict[str, Any] = resp.json()
        positions = payload.get("data", {}).get("positions", [])

        for item in positions:
            pos_id = item.get("id")
            pos_url = str(item.get("positionUrl") or "").strip()
            if not pos_url and pos_id is not None:
                pos_url = f"/careers/job/{pos_id}"
            title = str(item.get("name") or "").strip()
            if not pos_url or not title:
                continue

            raw_url = pos_url if pos_url.startswith("http") else f"{base}{pos_url}"
            norm_url = normalize_url(raw_url)
            if norm_url in seen_urls:
                continue
            seen_urls.add(norm_url)

            if "work experience" in title.lower() and "intern" not in title.lower():
                title = f"{title} (Internship)"

            locs = [str(loc).strip() for loc in (item.get("locations") or []) if str(loc).strip()]
            location = "; ".join(locs)

            job = RawJob(
                canonical_url=norm_url,
                dedup_hash=compute_dedup_hash(cfg.name, title, location),
                source="eightfold",
                company=cfg.name,
                title=title,
                location=location,
                description_text="",
                posted_at=_parse_epoch_seconds(item.get("postedTs")),
                raw_id=str(pos_id) if pos_id is not None else None,
            )

            if pos_id is not None and (should_enrich is None or should_enrich(job)):
                try:
                    detail_resp = _get_with_backoff(
                        client,
                        details_url,
                        params={"position_id": pos_id, "domain": cfg.domain, "hl": "en"},
                        max_retries=2,
                        sleep_fn=sleep_fn,
                    )
                    detail_data = detail_resp.json().get("data") or {}
                    desc_html = str(detail_data.get("jobDescription") or "")
                    if desc_html:
                        job = job.model_copy(update={"description_text": html_to_text(desc_html)})
                except Exception:
                    pass

            jobs.append(job)
    return jobs


def _parse_workday_posted_on(
    value: str | None,
    *,
    now: datetime | None = None,
) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    lower = value.strip().lower()
    ref = now or datetime.now(UTC)
    if "today" in lower:
        return ref
    if "yesterday" in lower:
        return ref - timedelta(days=1)
    match = _WORKDAY_DAYS_RE.search(lower)
    if match:
        return ref - timedelta(days=int(match.group(1)))
    return None


def fetch_workday_portal(
    client: httpx.Client,
    cfg: WorkdayPortalConfig,
    *,
    should_enrich: Callable[[RawJob], bool] | None = None,
    now: datetime | None = None,
    max_pages: int = 5,
) -> list[RawJob]:
    """Fetch public jobs from a Workday CXS JSON portal (`wday/cxs/<tenant>/<site_id>/jobs`)."""
    base = cfg.base_url.rstrip("/")
    cxs_base = f"{base}/wday/cxs/{cfg.tenant}/{cfg.site_id}"
    search_url = f"{cxs_base}/jobs"
    headers = {"Accept": "application/json", "Content-Type": "application/json"}

    jobs: list[RawJob] = []
    seen_urls: set[str] = set()

    for search_text in cfg.search_texts or [""]:
        offset = 0
        for _ in range(max_pages):
            resp = client.post(
                search_url,
                json={
                    "appliedFacets": {},
                    "limit": cfg.limit,
                    "offset": offset,
                    "searchText": search_text,
                },
                headers=headers,
            )
            if resp.is_redirect:
                location = resp.headers.get("location", "unknown")
                logger.warning(
                    "Workday portal %s redirected (HTTP %s -> %s); skipping.",
                    cfg.name,
                    resp.status_code,
                    location,
                )
                return jobs
            resp.raise_for_status()
            try:
                payload: dict[str, Any] = resp.json()
            except ValueError:
                logger.warning(
                    "Workday portal %s returned non-JSON response (HTTP %s, content-type=%s); skipping.",
                    cfg.name,
                    resp.status_code,
                    resp.headers.get("content-type", "unknown"),
                )
                return jobs
            postings = payload.get("jobPostings") or []
            total = int(payload.get("total") or 0)
            if not postings:
                break

            for item in postings:
                title = str(item.get("title") or "").strip()
                ext_path = str(item.get("externalPath") or "").strip()
                if not title or not ext_path:
                    continue

                norm_url = normalize_url(f"{base}/{cfg.site_id}{ext_path}")
                if norm_url in seen_urls:
                    continue
                seen_urls.add(norm_url)

                location = str(item.get("locationsText") or "").strip()
                bullets = [str(b).strip() for b in (item.get("bulletFields") or []) if str(b).strip()]
                raw_id = bullets[0] if bullets else None
                posted_at = _parse_workday_posted_on(item.get("postedOn"), now=now)

                job = RawJob(
                    canonical_url=norm_url,
                    dedup_hash=compute_dedup_hash(cfg.name, title, location),
                    source="workday",
                    company=cfg.name,
                    title=title,
                    location=location,
                    description_text="",
                    posted_at=posted_at,
                    raw_id=raw_id,
                )

                if should_enrich is None or should_enrich(job):
                    try:
                        detail_resp = client.get(f"{cxs_base}{ext_path}", headers={"Accept": "application/json"})
                        if detail_resp.status_code == 200:
                            info = detail_resp.json().get("jobPostingInfo") or {}
                            desc_html = str(info.get("jobDescription") or "")
                            ext_url = str(info.get("externalUrl") or "").strip()
                            start_dt = _parse_iso_datetime(info.get("startDate"))
                            updates: dict[str, Any] = {}
                            if desc_html:
                                updates["description_text"] = html_to_text(desc_html)
                            if ext_url:
                                updates["canonical_url"] = normalize_url(ext_url)
                            if start_dt is not None:
                                updates["posted_at"] = start_dt
                            if updates:
                                job = job.model_copy(update=updates)
                    except Exception:
                        pass

                jobs.append(job)

            offset += len(postings)
            if offset >= total:
                break

    return jobs


def fetch_all_portals(
    cfg: PortalsConfig,
    *,
    is_seen: Callable[[str], bool] | None = None,
    should_enrich: Callable[[RawJob], bool] | None = None,
    client: httpx.Client | None = None,
    timeout_seconds: float = 20.0,
) -> tuple[list[RawJob], list[str]]:
    """Fetch jobs across all configured direct Egypt and tech-giant portals."""
    if not cfg.enabled:
        return [], []

    all_jobs: list[RawJob] = []
    errors: list[str] = []

    owns_client = client is None
    active_client = client or httpx.Client(
        timeout=timeout_seconds,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"},
    )
    try:
        if cfg.theintern.enabled:
            try:
                all_jobs.extend(
                    fetch_theintern(active_client, cfg.theintern, is_seen=is_seen)
                )
            except Exception as exc:
                errors.append(f"portal/theintern: {exc}")

        if cfg.amazon.enabled:
            try:
                all_jobs.extend(fetch_amazon_portal(active_client, cfg.amazon))
            except Exception as exc:
                errors.append(f"portal/amazon: {exc}")

        for ef_cfg in cfg.eightfold:
            try:
                all_jobs.extend(
                    fetch_eightfold_portal(
                        active_client,
                        ef_cfg,
                        should_enrich=should_enrich,
                    )
                )
            except Exception as exc:
                errors.append(f"portal/{ef_cfg.name}: {exc}")

        for wd_cfg in cfg.workday:
            try:
                all_jobs.extend(
                    fetch_workday_portal(
                        active_client,
                        wd_cfg,
                        should_enrich=should_enrich,
                    )
                )
            except Exception as exc:
                errors.append(f"portal/{wd_cfg.name}: {exc}")
    finally:
        if owns_client:
            active_client.close()

    return all_jobs, errors
