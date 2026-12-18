# Daily Job Discovery & Auto-Apply Pipeline

Lightweight, deterministic job discovery and human-in-the-loop auto-apply pipeline backed by local SQLite:

1. **Discover:** Queries public ATS JSON APIs (Greenhouse, Lever, Ashby, Workable, BambooHR), direct career portals (Amazon, Eightfold AI, Workday, TheIntern), public Telegram channels, and optional local SearXNG web search.
2. **Deduplicate:** Normalizes URLs and computes a secondary `(company, title, location)` hash in SQLite before scraping or calling any LLM.
3. **Pre-filter:** Applies `config.yaml` title, location, and freshness filters deterministically (persisting `filtered_out` URLs so they are not re-evaluated).
4. **Fetch & Clean:** Scrapes only unseen, pre-filtered non-ATS URLs via Firecrawl `/scrape` (Markdown, concurrency capped at 3).
5. **Extract & Rank:** Calls any OpenAI-compatible endpoint (e.g., **FreeLLMAPI**, OpenAI, OpenRouter, Ollama) with optional two-tier routing (`TRIAGE_MODEL` → `RANKER_MODEL`).
6. **Digest & Auto-Apply:** Writes an idempotent daily Markdown report (`output/YYYY-MM-DD.md`), serves a local zero-dependency Web UI (`http://127.0.0.1:8765`), and optionally pre-fills/submits Tier 1 ATS forms (`greenhouse`, `lever`, `ashby`, `workable`) with Patchright.

## Prerequisites

- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/)
- **OpenAI-compatible LLM endpoint** (e.g., local [FreeLLMAPI](http://localhost:3001/v1) or OpenAI/OpenRouter API key)
- **Optional — Docker & Docker Compose** (for self-hosted SearXNG broad web search)
- **Optional — Firecrawl API key** (cloud free/paid or self-hosted Docker, used only for `/scrape` on non-ATS URLs discovered by SearXNG)
- **Optional — Patchright browser** (only needed for auto-apply)

## Setup (Step-by-Step)

### 1. Clone and install dependencies

```bash
git clone https://github.com/tiborequiem/job-discovery.git
cd job-discovery
uv sync
```

### 2. Configure `.env`

```bash
cp .env.example .env
```

**FreeLLMAPI configuration (recommended):**

```dotenv
LLM_BASE_URL=http://localhost:3001/v1
LLM_API_KEY=your-freellmapi-key
LLM_MODEL=auto

# Optional two-tier routing (leave blank to use single LLM_MODEL)
# Example with FreeLLMAPI aliases:
# TRIAGE_MODEL=auto:fast
# RANKER_MODEL=auto:smart
TRIAGE_MODEL=
TRIAGE_BASE_URL=
TRIAGE_API_KEY=
RANKER_MODEL=

# Firecrawl (/scrape only; set to local Docker URL if self-hosting)
FIRECRAWL_BASE_URL=https://api.firecrawl.dev/v2
FIRECRAWL_API_KEY=your-firecrawl-key

# Optional local SearXNG JSON endpoint
SEARXNG_BASE_URL=http://localhost:8080

# Pipeline limits & local paths
DB_PATH=data/jobs.db
OUTPUT_DIR=output
MAX_LLM_CALLS_PER_RUN=50
REQUEST_TIMEOUT_SECONDS=45

# Auto-apply browser mode (false = headed browser for cleaner fingerprint)
APPLY_HEADLESS=false
# Ubuntu/Debian: chrome | Arch/CachyOS with bundled Chromium: leave empty
APPLY_BROWSER_CHANNEL=chrome

# Optional Telegram alerts for needs_human / submitted events
NOTIFY_TELEGRAM_BOT_TOKEN=
NOTIFY_TELEGRAM_CHAT_ID=
```

When `TRIAGE_MODEL` is set, cheap/fast triage runs first and only passing jobs (`relevant == true` and `triage_score >= limits.triage_min_score`, default `5`) are forwarded to `RANKER_MODEL` (or `LLM_MODEL`). Leave `TRIAGE_BASE_URL` / `TRIAGE_API_KEY` blank to reuse `LLM_BASE_URL` / `LLM_API_KEY`.

### 3. Configure `config.yaml`

```bash
cp config.example.yaml config.yaml
```

Edit `config.yaml` for the user's job search:

- `target_roles` — target titles used by the LLM scorer.
- `candidate_profile` — optional short paragraph (constraints, location, work authorization, graduation year) injected into scoring so ineligible roles get penalized.
- `filters` — `include_title_keywords`, `exclude_title_keywords`, `locations`, `allow_empty_location`, `max_age_days`.
- `limits` — `max_input_chars`, `scraper_concurrency` (capped at 3), optional `triage_min_score` (1–10).
- `ats_boards` — board slugs for `greenhouse`, `lever`, `ashby`, `workable`, and `bamboohr`.
- `searxng` — set `enabled: true` and customize `queries`, `time_range`, `max_results_per_query`, `blocked_domains`.
- `telegram` — set `enabled: true` and list public channel usernames under `channels`.
- `portals` — set `enabled: true` and toggle `theintern`, `amazon`, `eightfold`, `workday`.
- `apply` — optional block controlling auto-apply safety guardrails (`enabled`, `min_fit_score: 8`, `require_no_red_flags: true`, `allowed_ats: [greenhouse, lever, ashby, workable]`, `company_cooldown_days: 14`, `max_applies_per_day: 5`, `tailor_resume: false`, and `notifications`).

### 4. (Optional) Start local SearXNG

Only needed if `searxng.enabled: true` in `config.yaml`:

```bash
docker compose up -d
```

Verify SearXNG returns JSON results (and check that `unresponsive_engines` doesn't show `CAPTCHA` or `Suspended`):

```bash
curl -sS --max-time 5 "http://127.0.0.1:8080/search?q=test&format=json" | head -c 400
```

`searxng/settings.yml` already enables `json` output format.

### 5. (Optional) Auto-Apply & Human-in-the-Loop Setup

1. **Populate the Candidate Truth Vault (gitignored):**

   ```bash
   cp candidate/profile.example.yaml candidate/profile.yaml
   cp candidate/answers_bank.example.yaml candidate/answers_bank.yaml
   # Optional: for zero-hallucination bullet/skill tailoring
   cp candidate/master_resume.example.yaml candidate/master_resume.yaml
   ```

   Place your PDF resume at the `resume_path` specified in `candidate/profile.yaml`.

2. **Install a browser for Patchright:**

   - **Ubuntu/Debian:** `uv run patchright install chrome` (keep `APPLY_BROWSER_CHANNEL=chrome` in `.env`).
   - **Arch/CachyOS (no Chrome installer support):** install bundled Chromium with no sudo:
     ```bash
     uv run patchright install chromium
     ```
     and set `APPLY_BROWSER_CHANNEL=` (empty) in `.env` — **or** install Google Chrome from AUR (`paru -S google-chrome` / `yay -S google-chrome`) and keep `APPLY_BROWSER_CHANNEL=chrome`.

3. **Test safely with `--dry-run` before `--live`:**

   ```bash
   # Queue eligible extracted jobs from SQLite
   uv run python -m src.cli apply-queue

   # Pre-fill forms and capture pre_submit.png + answers.json without submitting
   uv run python -m src.cli apply --limit 3 --dry-run

   # Review screenshots in the Web UI (Apply Queue tab), then submit live when ready
   uv run python -m src.cli apply --limit 1 --live
   ```

4. **Optional notifications:**
   - Set `NOTIFY_TELEGRAM_BOT_TOKEN` and `NOTIFY_TELEGRAM_CHAT_ID` in `.env`.
   - Under `apply.notifications` in `config.yaml`, set `telegram_enabled: true` and/or `desktop_enabled: true` (`notify-send`).

## Verify Installation

Run these before scheduling anything:

```bash
# Unit tests
uv run pytest -q

# CLI sanity check
uv run python -m src.cli --help

# Fetch a single ATS board without writing to SQLite
uv run python -m src.cli test-source greenhouse stripe --limit 5

# Preview discovery, dedup, and pre-filtering without LLM calls or DB writes
uv run python -m src.cli run --dry-run

# Inspect SQLite totals
uv run python -m src.cli stats
```

## Daily Workflow

Discovery is intentionally split into two commands that work together:

- **Daily (`--sources searxng`)** = broad web search across SearXNG + Firecrawl (slower, uses scrape credits).
- **Fast / 20-min (`--sources ats,portals,telegram`)** = known direct sources + auto-queue/auto-apply (picks up eligible jobs from **all** sources already in SQLite, including earlier SearXNG hits).

```bash
# 1. Daily broad search (SearXNG + Firecrawl)
uv run python -m src.cli run --sources searxng

# 2. Fast lookup on known sources + auto-queue + auto-apply
#    Safe dry-run (fills forms, does NOT submit):
uv run python -m src.cli run --sources ats,portals,telegram --auto-queue --auto-apply
#    Live mode (submits applications):
uv run python -m src.cli run --sources ats,portals,telegram --auto-queue --auto-apply --live

# 3. Open the local Web UI (http://127.0.0.1:8765)
uv run python -m src.web --open
```

Prefer a single command that queries all 4 sources at once? Just omit `--sources`:

```bash
uv run python -m src.cli run
```

## Split `systemd` User Timers (Recommended)

Ready-to-use templates live in `deploy/systemd/`:

- `job-discovery-daily.timer` (`OnCalendar=*-*-* 08:00:00`, `Persistent=true`): runs `--sources searxng` once daily.
- `job-discovery-fast.timer` (`OnCalendar=*:0/20`, `RandomizedDelaySec=120`, `Persistent=true`): runs `--sources ats,portals,telegram --auto-queue --auto-apply --live` (guarded by `data/.pipeline.lock` so overlapping runs exit cleanly).

Copy the templates, update `WorkingDirectory` to the absolute repo path and `ExecStart` to `$(which uv)`, then enable:

```bash
mkdir -p ~/.config/systemd/user
cp deploy/systemd/job-discovery-* ~/.config/systemd/user/
# Edit WorkingDirectory and uv path in ~/.config/systemd/user/job-discovery-*.service
systemctl --user daemon-reload
systemctl --user enable --now job-discovery-fast.timer job-discovery-daily.timer
systemctl --user list-timers 'job-discovery-*'
```

Useful controls:

```bash
# View recent logs
journalctl --user -u job-discovery-fast.service -u job-discovery-daily.service -n 50

# Disable both timers
systemctl --user disable --now job-discovery-fast.timer job-discovery-daily.timer
```

*(Note: `job-discovery-fast.service` includes `--live`. Remove `--live` until you've verified dry-run screenshots in the Web UI.)*

### Cron Alternative (Once-a-Day)

Edit your user crontab (`crontab -e`) and replace `/path/to/...` using `which uv`:

```cron
0 8 * * * cd /path/to/job-discovery && /path/to/uv run python -m src.cli run >> /path/to/job-discovery/output/cron.log 2>&1
```

## Troubleshooting

- **`--sources searxng` prints `Discovered: 0 | Failed: 0`:** Check `curl -sS "http://127.0.0.1:8080/search?q=test&format=json" | head -c 400`. If `unresponsive_engines` shows `CAPTCHA` or `Suspended`, wait for rate limits to clear or configure alternative engines in `searxng/settings.yml` and restart Docker (`docker compose restart searxng`).
- **`Auto-queue: enqueued=0 | skipped=N`:** Qualifying extracted jobs may already be queued/applied, in cooldown, or hosted on a custom portal outside `apply.allowed_ats` (`greenhouse`, `lever`, `ashby`, `workable`). Review them in the Web UI.
- **LLM timeout with FreeLLMAPI:** Increase `REQUEST_TIMEOUT_SECONDS` (e.g., `45`–`60`) in `.env` and confirm the FreeLLMAPI server is listening at `LLM_BASE_URL`.
- **Patchright browser fails to launch on Arch/CachyOS:** Run `uv run patchright install chromium` and set `APPLY_BROWSER_CHANNEL=` (empty) in `.env`.
- **`Another job-discovery run holds the pipeline lock`:** Safe no-op — a timer or manual run is already executing.

## Notes for Setup Agents

If an AI coding agent is setting this repository up for a user:

1. **Ask the user** for their target roles, locations, FreeLLMAPI base URL/key (and model or `auto` alias), optional Firecrawl key, and candidate profile/resume details — never invent or hardcode credentials or personal info.
2. **Never commit** `.env`, `config.yaml`, `candidate/*.yaml`, `candidate/resumes/`, `data/`, or `output/` (all are gitignored).
3. Run `uv run pytest -q`, `uv run python -m src.cli run --dry-run`, and (if using auto-apply) `uv run python -m src.cli apply --limit 1 --dry-run` before enabling `--live` or systemd timers.
4. Keep `job-discovery-fast.service` in dry-run mode (omit `--live`) until the user explicitly approves live submissions after inspecting `pre_submit.png` in the Web UI.
5. Do not bypass CAPTCHAs or scrape LinkedIn/Indeed directly.
