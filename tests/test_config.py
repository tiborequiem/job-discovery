"""Unit tests for configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import load_settings, load_yaml_config


def test_load_yaml_config_valid(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
target_roles:
  - Backend Engineer
filters:
  include_title_keywords: ["backend"]
  exclude_title_keywords: ["intern"]
  locations: ["remote"]
  max_age_days: 7
ats_boards:
  greenhouse: ["stripe"]
  lever: ["spotify"]
  ashby: ["linear"]
""",
        encoding="utf-8",
    )

    cfg = load_yaml_config(cfg_file)
    assert cfg.target_roles == ["Backend Engineer"]
    assert cfg.filters.include_title_keywords == ["backend"]
    assert cfg.filters.max_age_days == 7
    assert cfg.ats_boards.greenhouse == ["stripe"]
    assert cfg.ats_boards.lever == ["spotify"]
    assert cfg.ats_boards.ashby == ["linear"]


def test_load_yaml_config_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_yaml_config(tmp_path / "missing.yaml")


def test_load_settings_reads_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("FIRECRAWL_BASE_URL", raising=False)

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("target_roles: []\n", encoding="utf-8")

    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_MODEL=test-model\nFIRECRAWL_BASE_URL=http://localhost:3002/v1\nMAX_LLM_CALLS_PER_RUN=12\n",
        encoding="utf-8",
    )

    env, _ = load_settings(config_path=cfg_file, env_file=env_file)
    assert env.llm_model == "test-model"
    assert env.firecrawl_base_url == "http://localhost:3002/v1"
    assert env.max_llm_calls_per_run == 12
