"""Zero-hallucination resume bullet tailoring and single-page PDF export."""

from __future__ import annotations

import html
import json
import logging
from pathlib import Path
from typing import Any, Callable

import yaml
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from src.config import AppConfig, EnvSettings
from src.llm import parse_json_payload
from src.models import JobPosting

logger = logging.getLogger(__name__)

TAILOR_SYSTEM_PROMPT = """You are a strict resume tailoring selector.
You receive a target job posting and a candidate's verified master resume containing explicit IDs for skill categories, experience entries, project entries, and bullet points.

STRICT ANTI-HALLUCINATION RULES:
1. Return ONLY verified IDs from the provided master resume.
2. NEVER invent new IDs, and NEVER rewrite or generate bullet text.
3. Order the selected IDs by relevance to the target job.

Return ONLY a valid JSON object with these exact keys:
{
  "skill_categories_order": ["category names from master.skills"],
  "selected_experience_ids": ["experience ids"],
  "selected_project_ids": ["project ids"],
  "selected_bullet_ids": ["bullet ids"]
}"""


class ResumeHeader(BaseModel):
    """Candidate contact header in `master_resume.yaml`."""

    name: str
    email: str
    phone: str = ""
    location: str = ""
    links: list[str] = Field(default_factory=list)


class EducationEntry(BaseModel):
    """Education block entry."""

    institution: str
    degree: str
    location: str = ""
    graduation: str = ""
    gpa: str = ""


class ResumeBullet(BaseModel):
    """Single immutable bullet with a unique ID."""

    id: str
    text: str


class ExperienceEntry(BaseModel):
    """Work/internship experience entry."""

    id: str
    role: str
    company: str
    location: str = ""
    dates: str = ""
    bullets: list[ResumeBullet] = Field(default_factory=list)


class ProjectEntry(BaseModel):
    """Project entry."""

    id: str
    name: str
    tech: str = ""
    link: str = ""
    bullets: list[ResumeBullet] = Field(default_factory=list)


class MasterResume(BaseModel):
    """Verified master resume structure loaded from `candidate/master_resume.yaml`."""

    header: ResumeHeader
    education: list[EducationEntry] = Field(default_factory=list)
    skills: dict[str, list[str]] = Field(default_factory=dict)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)


class TailorSelection(BaseModel):
    """Strict ID-only selection returned by the tailoring LLM call."""

    skill_categories_order: list[str] = Field(default_factory=list)
    selected_experience_ids: list[str] = Field(default_factory=list)
    selected_project_ids: list[str] = Field(default_factory=list)
    selected_bullet_ids: list[str] = Field(default_factory=list)


def load_master_resume(path: Path) -> MasterResume:
    """Load and validate `master_resume.yaml`."""
    if not path.exists():
        raise FileNotFoundError(
            f"Master resume not found: {path}. Copy candidate/master_resume.example.yaml to {path}."
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Master resume {path} must be a YAML mapping")
    return MasterResume.model_validate(raw)


def _default_selection(master: MasterResume) -> TailorSelection:
    bullet_ids = [b.id for exp in master.experience for b in exp.bullets] + [
        b.id for proj in master.projects for b in proj.bullets
    ]
    return TailorSelection(
        skill_categories_order=list(master.skills.keys()),
        selected_experience_ids=[e.id for e in master.experience],
        selected_project_ids=[p.id for p in master.projects],
        selected_bullet_ids=bullet_ids,
    )


def filter_verified_selection(master: MasterResume, raw_selection: TailorSelection) -> TailorSelection:
    """Filter LLM-returned IDs strictly against verified IDs in `master`."""
    valid_skill_cats = [c for c in raw_selection.skill_categories_order if c in master.skills]
    for cat in master.skills:
        if cat not in valid_skill_cats:
            valid_skill_cats.append(cat)

    exp_ids_set = {e.id for e in master.experience}
    proj_ids_set = {p.id for p in master.projects}
    bullet_ids_set = {b.id for e in master.experience for b in e.bullets} | {
        b.id for p in master.projects for b in p.bullets
    }

    verified_exp = [eid for eid in dict.fromkeys(raw_selection.selected_experience_ids) if eid in exp_ids_set]
    verified_proj = [pid for pid in dict.fromkeys(raw_selection.selected_project_ids) if pid in proj_ids_set]
    verified_bullets = [bid for bid in dict.fromkeys(raw_selection.selected_bullet_ids) if bid in bullet_ids_set]

    if len(verified_bullets) < 2:
        return _default_selection(master)

    if not verified_exp and master.experience:
        verified_exp = [
            e.id for e in master.experience if any(b.id in verified_bullets for b in e.bullets)
        ] or [e.id for e in master.experience]
    if not verified_proj and master.projects:
        verified_proj = [
            p.id for p in master.projects if any(b.id in verified_bullets for b in p.bullets)
        ]

    return TailorSelection(
        skill_categories_order=valid_skill_cats,
        selected_experience_ids=verified_exp,
        selected_project_ids=verified_proj,
        selected_bullet_ids=verified_bullets,
    )


def render_tailored_resume_html(master: MasterResume, selection: TailorSelection) -> str:
    """Render a crisp, ATS-friendly single-page HTML document using only verified text."""
    h = master.header
    contact_parts = [p for p in [h.location, h.email, h.phone, *h.links] if p and p.strip()]
    contact_line = " &middot; ".join(html.escape(p.strip()) for p in contact_parts)

    edu_html = "".join(
        f"""
        <div class="entry">
          <div class="entry-head">
            <strong>{html.escape(edu.institution)}</strong>
            <span>{html.escape(edu.graduation)}</span>
          </div>
          <div class="entry-sub">
            <span>{html.escape(edu.degree)}{f" — GPA: {html.escape(edu.gpa)}" if edu.gpa else ""}</span>
            <span>{html.escape(edu.location)}</span>
          </div>
        </div>"""
        for edu in master.education
    )

    skills_html = "".join(
        f'<div class="skill-row"><strong>{html.escape(cat)}:</strong> '
        f'{html.escape(", ".join(master.skills[cat]))}</div>'
        for cat in selection.skill_categories_order
        if cat in master.skills and master.skills[cat]
    )

    selected_bullets_set = set(selection.selected_bullet_ids)
    exp_by_id = {e.id: e for e in master.experience}
    proj_by_id = {p.id: p for p in master.projects}

    exp_blocks: list[str] = []
    for eid in selection.selected_experience_ids:
        exp = exp_by_id.get(eid)
        if exp is None:
            continue
        bullets = [b for b in exp.bullets if b.id in selected_bullets_set] or list(exp.bullets)
        bullets_html = "".join(f"<li>{html.escape(b.text)}</li>" for b in bullets)
        exp_blocks.append(
            f"""
            <div class="entry">
              <div class="entry-head">
                <strong>{html.escape(exp.role)} — {html.escape(exp.company)}</strong>
                <span>{html.escape(exp.dates)}</span>
              </div>
              {f'<div class="entry-sub"><span>{html.escape(exp.location)}</span></div>' if exp.location else ""}
              <ul>{bullets_html}</ul>
            </div>"""
        )

    proj_blocks: list[str] = []
    for pid in selection.selected_project_ids:
        proj = proj_by_id.get(pid)
        if proj is None:
            continue
        bullets = [b for b in proj.bullets if b.id in selected_bullets_set] or list(proj.bullets)
        bullets_html = "".join(f"<li>{html.escape(b.text)}</li>" for b in bullets)
        proj_blocks.append(
            f"""
            <div class="entry">
              <div class="entry-head">
                <strong>{html.escape(proj.name)}{f" ({html.escape(proj.tech)})" if proj.tech else ""}</strong>
                <span>{html.escape(proj.link)}</span>
              </div>
              <ul>{bullets_html}</ul>
            </div>"""
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{html.escape(h.name)} — Resume</title>
  <style>
    @page {{ size: A4; margin: 12mm 14mm; }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 0; background: #ffffff; color: #111111;
      font-family: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
      font-size: 10pt; line-height: 1.38;
    }}
    header {{ text-align: center; border-bottom: 1.5px solid #111111; padding-bottom: 6px; margin-bottom: 10px; }}
    h1 {{ margin: 0 0 3px; font-size: 17pt; font-weight: 700; letter-spacing: 0.02em; }}
    .contact {{ font-size: 8.8pt; color: #222222; }}
    h2 {{
      margin: 10px 0 5px; font-size: 10pt; font-weight: 700;
      text-transform: uppercase; letter-spacing: 0.06em;
      border-bottom: 1px solid #333333; padding-bottom: 2px;
    }}
    .entry {{ margin-bottom: 7px; }}
    .entry-head, .entry-sub {{ display: flex; justify-content: space-between; gap: 10px; }}
    .entry-sub {{ font-size: 9pt; color: #333333; margin-bottom: 2px; }}
    ul {{ margin: 2px 0 0; padding-left: 16px; }}
    li {{ margin-bottom: 2px; }}
    .skill-row {{ margin-bottom: 2px; font-size: 9.4pt; }}
  </style>
</head>
<body>
  <header>
    <h1>{html.escape(h.name)}</h1>
    <div class="contact">{contact_line}</div>
  </header>
  {f'<section><h2>Education</h2>{edu_html}</section>' if edu_html else ""}
  {f'<section><h2>Technical Skills</h2>{skills_html}</section>' if skills_html else ""}
  {f'<section><h2>Experience</h2>{"".join(exp_blocks)}</section>' if exp_blocks else ""}
  {f'<section><h2>Projects</h2>{"".join(proj_blocks)}</section>' if proj_blocks else ""}
</body>
</html>"""


def _render_html_to_pdf_patchright(html_content: str, output_pdf_path: Path) -> None:
    from patchright.sync_api import sync_playwright

    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.set_content(html_content, wait_until="load")
            page.pdf(
                path=str(output_pdf_path),
                format="A4",
                print_background=True,
                margin={"top": "12mm", "bottom": "12mm", "left": "14mm", "right": "14mm"},
            )
        finally:
            browser.close()


def _select_tailor_ids_via_llm(
    job_posting: JobPosting,
    master: MasterResume,
    env: EnvSettings,
    *,
    llm_client: Any | None = None,
) -> TailorSelection:
    if llm_client is None:
        if not env.llm_api_key.strip() or not env.llm_model.strip():
            raise ValueError("LLM credentials not configured")
        client_kwargs: dict[str, Any] = {
            "api_key": env.llm_api_key,
            "timeout": env.request_timeout_seconds,
        }
        if env.llm_base_url.strip():
            client_kwargs["base_url"] = env.llm_base_url
        llm_client = OpenAI(**client_kwargs)

    prompt_payload = {
        "target_job": {
            "company": job_posting.company,
            "title": job_posting.title,
            "skills": job_posting.skills,
            "match_reasons": job_posting.match_reasons,
        },
        "master_resume": {
            "skill_categories": list(master.skills.keys()),
            "experience": [
                {
                    "id": e.id,
                    "role": e.role,
                    "company": e.company,
                    "bullets": [{"id": b.id, "text": b.text} for b in e.bullets],
                }
                for e in master.experience
            ],
            "projects": [
                {
                    "id": p.id,
                    "name": p.name,
                    "tech": p.tech,
                    "bullets": [{"id": b.id, "text": b.text} for b in p.bullets],
                }
                for p in master.projects
            ],
        },
    }
    model = env.llm_model.strip() or "gpt-4o-mini"
    response = llm_client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": TAILOR_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(prompt_payload, indent=2)},
        ],
    )
    content = (response.choices[0].message.content or "").strip()
    parsed = parse_json_payload(content)
    raw_selection = TailorSelection.model_validate(parsed)
    return filter_verified_selection(master, raw_selection)


def tailor_resume_for_job(
    job_posting: JobPosting | None,
    master_resume_path: Path,
    output_pdf_path: Path,
    env: EnvSettings,
    app_cfg: AppConfig,
    *,
    fallback_resume_path: Path | None = None,
    llm_client: Any | None = None,
    pdf_renderer: Callable[[str, Path], None] | None = None,
) -> Path:
    """Tailor resume bullets/skills from `master_resume_path` without inventing text and export PDF."""
    fallback = fallback_resume_path or app_cfg.apply.profile_path
    if not app_cfg.apply.tailor_resume:
        return fallback
    if job_posting is None:
        return fallback

    try:
        master = load_master_resume(master_resume_path)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        logger.warning("Resume tailoring skipped (%s); falling back to %s.", exc, fallback)
        return fallback

    try:
        selection = _select_tailor_ids_via_llm(
            job_posting,
            master,
            env,
            llm_client=llm_client,
        )
    except Exception as exc:
        logger.warning("Tailor LLM selection failed (%s); using default master resume order.", exc)
        selection = _default_selection(master)

    try:
        html_doc = render_tailored_resume_html(master, selection)
        renderer = pdf_renderer or _render_html_to_pdf_patchright
        renderer(html_doc, output_pdf_path)
        return output_pdf_path
    except Exception as exc:
        logger.warning("Tailored PDF generation failed (%s); falling back to %s.", exc, fallback)
        return fallback
