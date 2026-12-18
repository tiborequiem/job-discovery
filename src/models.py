"""Shared Pydantic v2 models for the daily job discovery pipeline."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

SourceName = Literal[
    "greenhouse",
    "lever",
    "ashby",
    "workable",
    "bamboohr",
    "telegram",
    "searxng",
    "theintern",
    "amazon",
    "eightfold",
    "workday",
]
UrlStatus = Literal["discovered", "filtered_out", "extracted", "failed"]
UserJobStatus = Literal["inbox", "saved", "applied", "hidden"]


class RawJob(BaseModel):
    """Normalized job record returned by deterministic source fetchers."""

    canonical_url: str
    dedup_hash: str
    source: SourceName
    company: str
    title: str
    location: str = ""
    description_text: str = ""
    posted_at: datetime | None = None
    raw_id: str | None = None


class JobPosting(BaseModel):
    """Structured job record extracted and scored by the LLM layer."""

    canonical_url: str
    company: str
    title: str
    location: str = ""
    remote_policy: Literal["remote", "hybrid", "onsite", "unknown"] = "unknown"
    salary_range: str | None = None
    fit_score: int = Field(ge=1, le=10)
    match_reasons: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    summary: str


class RunStats(BaseModel):
    """Counters recorded for each pipeline execution."""

    run_id: int | None = None
    discovered_count: int = 0
    skipped_duplicate_count: int = 0
    filtered_out_count: int = 0
    extracted_count: int = 0
    failed_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
