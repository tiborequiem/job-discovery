"""Candidate truth vault models and YAML loaders (`profile.yaml` and `answers_bank.yaml`)."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator


class CandidateProfile(BaseModel):
    """Structured candidate facts used solely for deterministic/strict form filling."""

    first_name: str
    last_name: str
    email: str
    phone: str
    location: str = ""
    linkedin_url: str = ""
    github_url: str = ""
    portfolio_url: str = ""
    university: str = ""
    degree: str = ""
    graduation_year: int | str | None = None
    gpa: str | float | None = None
    work_authorization: dict[str, str] = Field(default_factory=dict)
    resume_path: Path

    @field_validator("first_name", "last_name", "email", "phone")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty")
        return cleaned

    @field_validator("email")
    @classmethod
    def _valid_email(cls, value: str) -> str:
        if "@" not in value or "." not in value.split("@", 1)[-1]:
            raise ValueError("must be a valid email address")
        return value


class AnswerRule(BaseModel):
    """Single deterministic answer rule matched against question label keywords."""

    id: str
    patterns: list[str]
    answer: str
    type: Literal["text", "boolean", "select"] = "text"

    @field_validator("id", "answer")
    @classmethod
    def _non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty")
        return cleaned

    @field_validator("patterns")
    @classmethod
    def _non_empty_patterns(cls, value: list[str]) -> list[str]:
        cleaned = [p.strip() for p in value if p and p.strip()]
        if not cleaned:
            raise ValueError("must contain at least one non-empty pattern")
        return cleaned


class AnswersBank(BaseModel):
    """Collection of deterministic Q&A rules for application forms."""

    rules: list[AnswerRule] = Field(default_factory=list)


def load_candidate_profile(path: Path = Path("candidate/profile.yaml")) -> CandidateProfile:
    """Load and validate candidate profile YAML from `path`."""
    if not path.exists():
        raise FileNotFoundError(
            f"Candidate profile not found: {path}. "
            f"Copy candidate/profile.example.yaml to {path} and fill in your details."
        )
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in candidate profile {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(f"Candidate profile {path} must be a YAML mapping")

    try:
        return CandidateProfile.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Invalid candidate profile in {path}: {exc}") from exc


def load_answers_bank(path: Path = Path("candidate/answers_bank.yaml")) -> AnswersBank:
    """Load and validate candidate answers bank YAML from `path`."""
    if not path.exists():
        raise FileNotFoundError(
            f"Answers bank not found: {path}. "
            f"Copy candidate/answers_bank.example.yaml to {path} and customize your answers."
        )
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in answers bank {path}: {exc}") from exc

    if raw is None:
        return AnswersBank(rules=[])
    if isinstance(raw, list):
        raw = {"rules": raw}
    elif not isinstance(raw, dict):
        raise ValueError(f"Answers bank {path} must be a YAML mapping or list of rules")

    try:
        return AnswersBank.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Invalid answers bank in {path}: {exc}") from exc


def _slugify_rule_id(pattern: str, existing_ids: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", pattern.lower()).strip("_")[:40] or "rule"
    candidate = base
    idx = 2
    while candidate in existing_ids:
        candidate = f"{base}_{idx}"
        idx += 1
    return candidate


def append_answer_rule(
    answers_path: Path,
    *,
    pattern: str,
    answer: str,
    answer_type: Literal["text", "boolean", "select"] = "text",
    rule_id: str | None = None,
) -> AnswerRule:
    """Append an answer rule to `answers_path` atomically, avoiding duplicate `(pattern, answer)` entries."""
    clean_pattern = pattern.strip()
    clean_answer = answer.strip()
    if not clean_pattern or not clean_answer:
        raise ValueError("Both pattern and answer must be non-empty")

    bank = load_answers_bank(answers_path) if answers_path.exists() else AnswersBank(rules=[])
    norm_pattern = clean_pattern.lower()
    for existing in bank.rules:
        if existing.answer.strip() == clean_answer and any(
            p.strip().lower() == norm_pattern for p in existing.patterns
        ):
            return existing

    existing_ids = {r.id for r in bank.rules}
    resolved_id = (rule_id or "").strip() or _slugify_rule_id(clean_pattern, existing_ids)
    new_rule = AnswerRule(
        id=resolved_id,
        patterns=[clean_pattern],
        answer=clean_answer,
        type=answer_type,
    )
    bank.rules.append(new_rule)

    answers_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = yaml.safe_dump(
        bank.model_dump(mode="json"),
        sort_keys=False,
        allow_unicode=True,
    )
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{answers_path.name}.",
        suffix=".tmp",
        dir=str(answers_path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
        os.replace(tmp_name, answers_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return new_rule
