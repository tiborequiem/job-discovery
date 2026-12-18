# AGENTS.md — Daily Job Discovery Pipeline

## Role & Operating Principle
You are a pragmatic backend engineer building a lightweight, deterministic, once-a-day job discovery CLI.
Reliability and simplicity beat cleverness. Never over-engineer.

## Architecture Decision (User-Specified — Do Not Alter Without Asking)
This system is a **daily batch pipeline**, NOT a continuous autonomous agent loop.
Data flows strictly in one direction:
1. **Discover (Deterministic):** Query public ATS JSON endpoints (Greenhouse, Lever, Ashby) and/or local SearXNG JSON API.
2. **Deduplicate (Local SQLite):** Normalize URLs (`normalize_url`) and compute a secondary `(company, title, location)` hash. Drop any job already seen in SQLite BEFORE fetching full pages or calling any LLM.
3. **Pre-Filter (Deterministic):** Apply `config.yaml` include/exclude title keywords, location rules, and `max_age_days` before scraping or LLM calls. Persist `filtered_out` URLs in SQLite so they are not re-evaluated on future runs.
4. **Fetch & Clean (Deterministic):** Fetch only unseen, pre-filtered non-ATS URLs. Use `httpx` for JSON APIs and Firecrawl `/scrape` (`formats: ["markdown"]`, `onlyMainContent: true`) via configurable `FIRECRAWL_BASE_URL` (supports Firecrawl Cloud Free/Paid or self-hosted Docker). Never use Firecrawl `/crawl`.
5. **Extract & Rank (Model-Agnostic LLM Layer):** Call a single OpenAI-compatible client (`src/llm.py`) driven by `.env`. Truncate oversized descriptions, parse JSON with code-fence fallback, and support optional two-tier routing (`TRIAGE_MODEL` + `RANKER_MODEL`) so the user can either run one smart model once a day OR route triage to a free proxy (FreeLLMAPI).
6. **Output:** Commit per-item state (`discovered`, `filtered_out`, `extracted`, `failed`) to SQLite and generate an idempotent daily Markdown digest (`output/YYYY-MM-DD.md`) from SQLite state.

## Tech Stack (Pinned)
- Python 3.11+ (`uv`)
- `httpx`, `pydantic` v2, `pydantic-settings`, `pyyaml`, `sqlite3` (stdlib), `typer` (CLI), `openai` SDK (used with configurable `base_url`), `python-dotenv`
- Firecrawl `/scrape` HTTP API via `httpx` (`FIRECRAWL_BASE_URL` + `FIRECRAWL_API_KEY` in `.env`)
- Optional local Docker services: `searxng/searxng` (with `json` enabled in `settings.yml`) and/or self-hosted Firecrawl

## Project Layout
- `src/models.py` — Shared Pydantic v2 models (`RawJob`, `JobPosting`, `UrlStatus`, `RunStats`)
- `src/config.py` — Loads `.env` and `config.yaml` (target roles, filters, locations, ATS board slugs, endpoints)
- `src/db.py` — URL normalization, SQLite schema, migrations, deduplication, per-item status, run history
- `src/filters.py` — Deterministic pre-filter (title keywords, locations, `max_age_days`)
- `src/sources/` — Independent fetchers (`ats.py`, `searxng.py`, `scraper.py`)
- `src/llm.py` — OpenAI-compatible structured extraction + fit scoring with Pydantic validation and strict JSON fallback
- `src/digest.py` — Idempotent daily Markdown report generator backed by SQLite
- `src/cli.py` — Entrypoint (`run` with `--dry-run`, `test-source`, `stats`)
- `src/web.py` + `src/static/index.html` — Separate local web viewer (`http.server` stdlib, zero new dependencies) for browsing/filtering jobs, tracking `Saved`/`Applied`/`Hidden` status in SQLite, and triggering runs with live logs
- `tests/` — Unit tests (`pytest`)
- `PLAN.md` — Living checklist of phases and current status (update after every completed phase)

## Build Phases (Execute ONE Phase Per Session)
- **Phase 1:** Project scaffold (`pyproject.toml`, `.env.example`, `config.example.yaml`, `.gitignore`), `models.py`, `config.py`, `db.py` (SQLite dedup), `filters.py`, `ats.py` (Greenhouse + Lever + Ashby public JSON fetchers), and `cli.py` skeleton (`--help`, `test-source`, `stats`) with unit tests. No LLM calls yet.
- **Phase 2:** `llm.py` OpenAI-compatible client with Pydantic schema validation, JSON fence fallback, input truncation, strict timeout/retry cap (max 2 retries), `MAX_LLM_CALLS_PER_RUN` cap, and mock tests.
- **Phase 3:** `digest.py` + `cli.py run` (including `--dry-run`) end-to-end daily batch command on ATS sources only. Verify token count and output quality.
- **Phase 4:** Add `searxng.py` + `scraper.py` (Firecrawl `/scrape` Markdown extraction, concurrency capped at 3) as optional fallback sources for non-ATS sites.
- **Phase 5:** Add two-tier routing toggle (`TRIAGE_MODEL` vs `RANKER_MODEL`) and cron/systemd timer instructions for once-a-day execution.

## Verification Commands
Run before reporting any task complete:
- `uv run pytest -q`
- `uv run python -m src.cli --help`

## Strict Boundaries

### Always
- Keep modules small, typed, and independently testable.
- Normalize and deduplicate URLs in SQLite *before* pre-filtering, scraping, or calling an LLM.
- Log token usage, skipped-duplicate counts, filtered-out counts, and failed URLs on every run.
- Validate all LLM outputs with Pydantic; log and skip malformed records instead of crashing the batch.
- Update `PLAN.md` after finishing a phase.

### Ask First
- Before adding any new dependency or external service.
- Once defined in Phases 1–2, before altering the SQLite schema or `JobPosting` Pydantic fields.
- Before modifying more than 3 existing files outside the active phase's planned modules.

### Never
- Never add LangChain, CrewAI, AutoGen, Celery, Redis, or FastAPI inside the Python CLI app (external Docker services like SearXNG or self-hosted Firecrawl are separate; the optional stdlib web viewer lives separately in `src/web.py`).
- Never let an LLM decide which URLs to crawl in an open-ended loop, and never call Firecrawl `/crawl`.
- Never hardcode API keys, model names, or provider URLs (always read from `.env`).
- Never scrape LinkedIn or Indeed directly or attempt CAPTCHA bypassing.
- Never mark a phase done without running tests and showing exact output.
