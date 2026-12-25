"""Configuration loading from `.env` and `config.yaml`."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvSettings(BaseSettings):
    """Runtime settings and secrets loaded from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    triage_model: str = ""
    triage_base_url: str = ""
    triage_api_key: str = ""
    ranker_model: str = ""

    firecrawl_base_url: str = "https://api.firecrawl.dev/v2"
    firecrawl_api_key: str = ""
    searxng_base_url: str = "http://localhost:8080"

    db_path: Path = Path("data/jobs.db")
    output_dir: Path = Path("output")
    max_llm_calls_per_run: int = Field(default=50, ge=1)
    request_timeout_seconds: float = Field(default=20.0, gt=0)
    apply_headless: bool = False
    apply_browser_channel: str = "chrome"
    notify_telegram_bot_token: str = ""
    notify_telegram_chat_id: str = ""


class FilterConfig(BaseModel):
    """Deterministic pre-filter rules applied before scraping or LLM calls."""

    include_title_keywords: list[str] = Field(default_factory=list)
    required_role_keywords: list[str] = Field(default_factory=list)
    exclude_title_keywords: list[str] = Field(default_factory=list)
    exclude_content_patterns: list[str] = Field(default_factory=list)
    reject_remote_region_hints: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    allow_empty_location: bool = True
    max_age_days: int | None = Field(default=14, ge=1)


class LimitsConfig(BaseModel):
    """Execution caps for scraping and LLM input size."""

    max_input_chars: int = Field(default=8000, ge=500)
    scraper_concurrency: int = Field(default=3, ge=1, le=5)
    triage_min_score: int = Field(default=5, ge=1, le=10)


class AtsBoardsConfig(BaseModel):
    """Configured public ATS board slugs grouped by provider."""

    greenhouse: list[str] = Field(default_factory=list)
    lever: list[str] = Field(default_factory=list)
    ashby: list[str] = Field(default_factory=list)
    workable: list[str] = Field(default_factory=list)
    bamboohr: list[str] = Field(default_factory=list)


class SearxngConfig(BaseModel):
    """Optional SearXNG fallback search configuration for non-ATS job discovery."""

    enabled: bool = False
    queries: list[str] = Field(default_factory=list)
    time_range: str | None = "week"
    max_results_per_query: int = Field(default=15, ge=1, le=50)
    blocked_domains: list[str] = Field(
        default_factory=lambda: ["linkedin.com", "indeed.com"]
    )


class TelegramConfig(BaseModel):
    """Optional public Telegram channel (`t.me/s/<channel>`) configuration."""

    enabled: bool = False
    channels: list[str] = Field(default_factory=list)
    max_age_days: int | None = Field(default=7, ge=1)


class AmazonPortalConfig(BaseModel):
    """Public Amazon Jobs (`amazon.jobs/en/search.json`) portal configuration."""

    enabled: bool = False
    country_codes: list[str] = Field(default_factory=lambda: ["EGY"])
    query: str = ""
    result_limit: int = Field(default=100, ge=1, le=100)


class EightfoldPortalConfig(BaseModel):
    """Public Eightfold AI (`api/pcsx/search`) tech giant career portal config."""

    name: str
    base_url: str
    domain: str
    queries: list[str] = Field(default_factory=lambda: ["intern"])
    location: str = "Egypt"
    limit: int = Field(default=25, ge=1, le=100)


class TheInternConfig(BaseModel):
    """Direct TheIntern.app (`sitemap.xml` + JSON-LD) portal configuration."""

    enabled: bool = False
    sitemap_url: str = "https://theintern.app/sitemap.xml"
    max_urls: int = Field(default=100, ge=1, le=500)


class WorkdayPortalConfig(BaseModel):
    """Public Workday (`wday/cxs/<tenant>/<site_id>/jobs`) career portal config."""

    name: str
    base_url: str
    tenant: str
    site_id: str
    search_texts: list[str] = Field(default_factory=lambda: ["Egypt"])
    limit: int = Field(default=20, ge=1, le=20)


class PortalsConfig(BaseModel):
    """Direct Egypt & tech-giant public career portal configurations."""

    enabled: bool = False
    theintern: TheInternConfig = Field(default_factory=TheInternConfig)
    amazon: AmazonPortalConfig = Field(default_factory=AmazonPortalConfig)
    eightfold: list[EightfoldPortalConfig] = Field(default_factory=list)
    workday: list[WorkdayPortalConfig] = Field(default_factory=list)


class NotificationsConfig(BaseModel):
    """Alerting configuration for `needs_human` and `submitted` apply events."""

    desktop_enabled: bool = False
    telegram_enabled: bool = False
    ui_base_url: str = "http://127.0.0.1:8765"
    notify_on: list[str] = Field(default_factory=lambda: ["needs_human", "submitted"])


class ApplyConfig(BaseModel):
    """Auto-apply pipeline configuration and safety guardrails (Phase 6A+)."""

    enabled: bool = False
    min_fit_score: int = Field(default=8, ge=1, le=10)
    require_no_red_flags: bool = True
    allowed_ats: list[str] = Field(
        default_factory=lambda: ["greenhouse", "lever", "ashby", "workable"]
    )
    company_cooldown_days: int = Field(default=14, ge=0)
    max_applies_per_day: int = Field(default=5, ge=1)
    min_dwell_seconds: float = Field(default=15.0, ge=0.0)
    inter_apply_delay_range: tuple[float, float] = (15.0, 40.0)
    profile_path: Path = Path("candidate/profile.yaml")
    answers_path: Path = Path("candidate/answers_bank.yaml")
    tailor_resume: bool = False
    master_resume_path: Path = Path("candidate/master_resume.yaml")
    browser_profile_dir: Path = Path("data/browser_profile")
    artifacts_dir: Path = Path("data/apply_artifacts")
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)

    @model_validator(mode="after")
    def _validate_delay_range(self) -> ApplyConfig:
        low, high = self.inter_apply_delay_range
        if low < 0 or high < low:
            raise ValueError("inter_apply_delay_range must satisfy 0 <= min <= max")
        return self


class AppConfig(BaseModel):
    """Top-level configuration loaded from `config.yaml`."""

    target_roles: list[str] = Field(default_factory=list)
    candidate_profile: str = ""
    filters: FilterConfig = Field(default_factory=FilterConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    ats_boards: AtsBoardsConfig = Field(default_factory=AtsBoardsConfig)
    searxng: SearxngConfig = Field(default_factory=SearxngConfig)
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)
    portals: PortalsConfig = Field(default_factory=PortalsConfig)
    apply: ApplyConfig = Field(default_factory=ApplyConfig)


def load_yaml_config(config_path: Path = Path("config.yaml")) -> AppConfig:
    """Load and validate `config.yaml` into `AppConfig`."""
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}. Copy config.example.yaml to {config_path}."
        )
    raw_data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(raw_data)


def load_settings(
    config_path: Path = Path("config.yaml"),
    env_file: Path | None = Path(".env"),
) -> tuple[EnvSettings, AppConfig]:
    """Load both `.env` settings and `config.yaml` application config."""
    env = EnvSettings(_env_file=env_file) if env_file is not None else EnvSettings(_env_file=None)
    app_cfg = load_yaml_config(config_path)
    return env, app_cfg
