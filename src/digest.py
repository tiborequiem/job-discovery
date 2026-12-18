"""Idempotent daily Markdown report generator backed by SQLite state."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

from src.db import Database
from src.models import JobPosting


def resolve_target_date(target_date: date | str | None = None) -> str:
    """Normalize a target date to `YYYY-MM-DD` (defaults to today UTC)."""
    if target_date is None:
        return datetime.now(UTC).date().isoformat()
    if isinstance(target_date, date):
        return target_date.isoformat()
    return date.fromisoformat(target_date).isoformat()


def _format_posting_section(posting: JobPosting) -> list[str]:
    location = posting.location or "Unspecified"
    salary = posting.salary_range or "Not specified"
    lines = [
        f"### [{posting.fit_score}/10] {posting.title} — {posting.company}",
        f"- **Location:** {location} | **Remote:** {posting.remote_policy} | **Salary:** {salary}",
        f"- **URL:** {posting.canonical_url}",
        "",
        posting.summary,
    ]
    if posting.skills:
        lines.append("")
        lines.append(f"**Skills:** {', '.join(posting.skills)}")
    if posting.match_reasons:
        lines.append("")
        lines.append("**Match Reasons:**")
        lines.extend(f"- {reason}" for reason in posting.match_reasons)
    if posting.red_flags:
        lines.append("")
        lines.append("**Red Flags:**")
        lines.extend(f"- {flag}" for flag in posting.red_flags)
    lines.append("")
    return lines


def render_digest_markdown(
    db: Database,
    target_date: date | str | None = None,
    *,
    failed_sources: Sequence[str] | None = None,
) -> str:
    """Render an idempotent daily Markdown digest from SQLite state."""
    date_str = resolve_target_date(target_date)
    summary = db.get_daily_summary(date_str)
    postings = db.get_extracted_postings(date_str)
    latest_run = db.get_latest_run(target_date=date_str)
    current_run_postings = (
        db.get_extracted_postings_for_run(latest_run, target_date=date_str)
        if latest_run is not None
        else []
    )
    by_status = summary["by_status"]

    lines: list[str] = [
        f"# Job Discovery Digest — {date_str}",
        "",
    ]
    if failed_sources:
        lines.append("## Failed Sources (Partial Run Warning)")
        lines.append("")
        lines.extend(f"- {err}" for err in failed_sources)
        lines.append("")

    lines.extend(
        [
            "## Summary",
            f"- **Extracted:** {by_status.get('extracted', 0)}",
            f"- **Filtered out:** {by_status.get('filtered_out', 0)}",
            f"- **Pending (`discovered`):** {by_status.get('discovered', 0)}",
            f"- **Failed:** {by_status.get('failed', 0)}",
            (
                f"- **Runs:** {summary['runs_count']} | "
                f"**Tokens (prompt / completion):** "
                f"{summary['prompt_tokens']} / {summary['completion_tokens']}"
            ),
            "",
        ]
    )

    if latest_run is not None:
        lines.append(f"## Newly Discovered (Current Run #{latest_run['id']})")
        lines.append("")
        if current_run_postings:
            for posting in current_run_postings:
                location = posting.location or "Unspecified"
                lines.append(
                    f"- **[{posting.fit_score}/10] {posting.title} — {posting.company}** "
                    f"({location} · {posting.remote_policy}) — {posting.canonical_url}"
                )
        else:
            lines.append("No newly discovered jobs extracted in the current run.")
        lines.append("")

    if not postings:
        lines.append(f"No extracted jobs for {date_str}.")
        lines.append("")
    else:
        top_matches = [p for p in postings if p.fit_score >= 7]
        other_matches = [p for p in postings if p.fit_score < 7]

        if top_matches:
            lines.append("## Top Matches (Score 7–10)")
            lines.append("")
            for posting in top_matches:
                lines.extend(_format_posting_section(posting))

        if other_matches:
            lines.append("## Other Evaluated Roles (Score 1–6)")
            lines.append("")
            for posting in other_matches:
                lines.extend(_format_posting_section(posting))

    failed_jobs = summary["failed_jobs"]
    if failed_jobs:
        lines.append("## Failed Extractions")
        lines.append("")
        for item in failed_jobs:
            lines.append(
                f"- **{item['company']} — {item['title']}** ({item['canonical_url']}): {item['error']}"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_daily_digest(
    db: Database,
    output_dir: Path | str,
    target_date: date | str | None = None,
    *,
    failed_sources: Sequence[str] | None = None,
) -> Path:
    """Generate and write `output/YYYY-MM-DD.md` idempotently from SQLite."""
    date_str = resolve_target_date(target_date)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    digest_path = out_dir / f"{date_str}.md"
    content = render_digest_markdown(
        db,
        target_date=date_str,
        failed_sources=failed_sources,
    )
    digest_path.write_text(content, encoding="utf-8")
    return digest_path
