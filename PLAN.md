# Daily Job Discovery Pipeline — Plan

## Status Overview
- [x] **Phase 1:** Project scaffold, `models.py`, `config.py`, `db.py` (SQLite dedup + URL normalization), `filters.py`, `ats.py` (Greenhouse + Lever + Ashby), `cli.py` skeleton, and unit tests
- [x] **Phase 2:** `llm.py` OpenAI-compatible client with Pydantic validation, truncation, retry/rate caps, and mock tests
- [x] **Phase 3:** `digest.py` (idempotent Markdown report from SQLite) + `cli.py run` (`--dry-run`) end-to-end on ATS sources
- [x] **Phase 4:** `searxng.py` + `scraper.py` (Firecrawl `/scrape` fallback, max concurrency 3)
- [x] **Phase 5:** Two-tier routing (`TRIAGE_MODEL` vs `RANKER_MODEL`) and cron/systemd timer setup

## Phase Notes
- **Phase 1 (Complete):** Created project scaffold in `/home/abdulrahman/.gemini/antigravity/scratch/job-discovery`, implemented `models.py`, `config.py`, `db.py`, `filters.py`, `sources/ats.py`, and `cli.py`, and verified `16 passed` via `uv run pytest -q` and `uv run python -m src.cli --help`.
- **Phase 2 (Complete):** Implemented `src/llm.py` (`LLMClient`, `truncate_description`, `parse_json_payload`, `ExtractionResult`) with Pydantic `JobPosting` validation, markdown code-fence JSON fallback, `max_input_chars` truncation, capped retries (max 2 retries), `MAX_LLM_CALLS_PER_RUN` enforcement, and token accounting; added mock tests in `tests/test_llm.py` (`25 passed`).
- **Phase 3 (Complete):** Added SQLite query helpers to `src/db.py` (`get_jobs_by_status`, `get_extracted_postings`, `get_daily_summary`), implemented idempotent `src/digest.py` (`render_digest_markdown`, `write_daily_digest`), wired `src/cli.py run` (with `--dry-run`) end-to-end on ATS sources, and added tests in `tests/test_digest.py` and `tests/test_cli.py`.
- **Phase 4 (Complete):** Added optional `SearxngConfig` in `src/config.py`, implemented `src/sources/searxng.py` (JSON search + domain blocklist for LinkedIn/Indeed) and `src/sources/scraper.py` (Firecrawl `/scrape` Markdown extraction with concurrency strictly capped at 3), wired non-ATS fallback into `src/cli.py run`, and added unit tests in `tests/test_searxng.py`, `tests/test_scraper.py`, and `tests/test_cli.py`.
- **Phase 5 (Complete):** Added two-tier routing (`TRIAGE_MODEL` / `TRIAGE_BASE_URL` / `TRIAGE_API_KEY` + `RANKER_MODEL` and `limits.triage_min_score`) in `src/config.py`, `src/llm.py`, `.env.example`, and `src/cli.py`; added `README.md` with quickstart, two-tier config, and `cron`/`systemd` user timer instructions; added Phase 5 unit tests in `tests/test_llm.py` and `tests/test_cli.py`.
