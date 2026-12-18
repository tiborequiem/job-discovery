# Daily Job Discovery CLI

Lightweight, deterministic, once-a-day job discovery pipeline:

1. **Discover:** Queries public ATS JSON APIs (Greenhouse, Lever, Ashby) and optional SearXNG JSON search.
2. **Deduplicate:** Normalizes URLs and computes a secondary `(company, title, location)` hash in SQLite before scraping or LLM calls.
3. **Pre-filter:** Applies `config.yaml` title, location, and freshness filters deterministically.
4. **Fetch & Clean:** Scrapes only unseen, pre-filtered non-ATS URLs via Firecrawl `/scrape` (Markdown, concurrency capped at 3).
5. **Extract & Rank:** Runs an OpenAI-compatible LLM (single model or optional two-tier `TRIAGE_MODEL` → `RANKER_MODEL`).
6. **Digest:** Writes an idempotent daily Markdown report to `output/YYYY-MM-DD.md`.

## Quickstart

```bash
uv sync
cp .env.example .env
cp config.example.yaml config.yaml
```

Test a single ATS board without writing to SQLite:

```bash
uv run python -m src.cli test-source greenhouse stripe --limit 5
```

Preview discovery, deduplication, and pre-filtering without LLM calls or DB writes:

```bash
uv run python -m src.cli run --dry-run
```

Run the full daily pipeline and inspect stored stats:

```bash
uv run python -m src.cli run
uv run python -m src.cli stats
```

Launch the optional local web GUI (`http://127.0.0.1:8765`) to filter jobs, track `Saved` / `Applied` / `Hidden` status, and trigger runs:

```bash
uv run python -m src.web --open
```

## Two-Tier LLM Routing

By default (when `TRIAGE_MODEL` is empty), every candidate is extracted and scored in one call using `LLM_MODEL`.

To route cheap/free relevance triage to `TRIAGE_MODEL` and send only passing jobs (`relevant == true` and `triage_score >= limits.triage_min_score`) to `RANKER_MODEL`:

```dotenv
# Primary / Ranker model
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your-ranker-api-key
LLM_MODEL=gpt-4o-mini

# Optional two-tier triage
TRIAGE_MODEL=llama-3.1-8b-instant
# Leave blank to reuse LLM_BASE_URL / LLM_API_KEY, or override for a separate proxy (e.g., FreeLLMAPI)
TRIAGE_BASE_URL=
TRIAGE_API_KEY=
RANKER_MODEL=gpt-4o
```

Adjust `limits.triage_min_score` (default `5`, range `1–10`) in `config.yaml` to control the triage cutoff.

## Auto-Apply & Human-in-the-Loop Setup

1. **Populate your Candidate Truth Vault (ignored by git):**

   ```bash
   cp candidate/profile.example.yaml candidate/profile.yaml
   cp candidate/answers_bank.example.yaml candidate/answers_bank.yaml
   # Optional: for zero-hallucination bullet/skill tailoring
   cp candidate/master_resume.example.yaml candidate/master_resume.yaml
   ```

   Place your PDF resume at the `resume_path` configured in `candidate/profile.yaml`.

2. **Install a Browser for Patchright:**

   - **Ubuntu/Debian:** `uv run patchright install chrome` (uses `APPLY_BROWSER_CHANNEL=chrome`).
   - **Arch/CachyOS (no Chrome installer support):** either install bundled Chromium with no sudo:
     ```bash
     uv run patchright install chromium
     ```
     and set `APPLY_BROWSER_CHANNEL=` in `.env`, **or** install real Chrome from AUR (`paru -S google-chrome` / `yay -S google-chrome`) and keep `APPLY_BROWSER_CHANNEL=chrome`.

   Set `APPLY_HEADLESS=false` in `.env` (headed mode gives a cleaner browser fingerprint).

3. **Test safely with `--dry-run` before `--live`:**

   ```bash
   # Queue eligible jobs from SQLite
   uv run python -m src.cli apply-queue

   # Pre-fill forms and capture pre_submit.png + answers.json without submitting
   uv run python -m src.cli apply --limit 3 --dry-run

   # Review screenshots in the Web UI (Apply Queue tab), then submit live when ready
   uv run python -m src.cli apply --limit 1 --live
   ```

4. **Configure Notifications (Optional):**

   - In `.env`, set `NOTIFY_TELEGRAM_BOT_TOKEN` and `NOTIFY_TELEGRAM_CHAT_ID`.
   - In `config.yaml` under `apply.notifications`, set `telegram_enabled: true` and/or `desktop_enabled: true` (`notify-send`).

## Split `systemd` User Timers (Recommended)

Ready-to-use templates live in `deploy/systemd/`:

- `job-discovery-fast.timer` (`OnCalendar=*:0/20`, `RandomizedDelaySec=120`): runs `ats,portals,telegram` + `--auto-queue --auto-apply --live` (guarded by `data/.pipeline.lock`).
- `job-discovery-daily.timer` (`OnCalendar=*-*-* 08:00:00`): runs the `searxng` pass once daily.

Adjust `WorkingDirectory` and the `uv` path in the `.service` files, then install and enable:

```bash
mkdir -p ~/.config/systemd/user
cp deploy/systemd/job-discovery-* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now job-discovery-fast.timer job-discovery-daily.timer
systemctl --user list-timers 'job-discovery-*'
```

## Once-a-Day Scheduling (Cron Alternative)

### Option A: `cron`

Edit your user crontab with `crontab -e` and run once daily at 08:00 local time:

```cron
0 8 * * * cd /path/to/job-discovery && /path/to/uv run python -m src.cli run >> /path/to/job-discovery/output/cron.log 2>&1
```

Find the exact `uv` path with `which uv`.

### Option B: `systemd` User Timer (Linux)

1. Create `~/.config/systemd/user/job-discovery.service`:

```ini
[Unit]
Description=Daily Job Discovery Pipeline
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
WorkingDirectory=/path/to/job-discovery
ExecStart=/path/to/uv run python -m src.cli run
```

2. Create `~/.config/systemd/user/job-discovery.timer`:

```ini
[Unit]
Description=Run Daily Job Discovery Pipeline once a day

[Timer]
OnCalendar=*-*-* 08:00:00
Persistent=true

[Install]
WantedBy=timers.target
```

3. Enable and verify the timer:

```bash
systemctl --user daemon-reload
systemctl --user enable --now job-discovery.timer
systemctl --user list-timers job-discovery.timer
```
