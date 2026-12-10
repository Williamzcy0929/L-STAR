"""Unit tests for Sol-tier mainline model policy."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _env_without_openai_key() -> dict:
    env = dict(os.environ)
    env["OPENAI_API_KEY"] = ""
    return env

from lstar.config import (
    DEFAULT_MODEL_NAME,
    is_gpt6_reasoning_model,
    model_supports_temperature,
    normalize_reasoning_effort,
)
from lstar.model_policy import (
    compare_default_to_mainline,
    parse_mainline_model,
    select_preferred_mainline,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECK_SCRIPT = REPO_ROOT / "scripts" / "check_default_openai_model.py"


def test_default_model_is_sol_mainline():
    parsed = parse_mainline_model(DEFAULT_MODEL_NAME)
    assert parsed is not None
    assert parsed.dated is False
    assert DEFAULT_MODEL_NAME.endswith("-sol")


@pytest.mark.parametrize(
    "model_id,expected",
    [
        ("gpt-6.2-sol", True),
        ("gpt-6.2-sol-2026-11-17", True),
        ("gpt-6-sol", True),
        ("gpt-6.2-astra", False),
        ("gpt-6.1-terra", False),
        ("gpt-6-luna", False),
        ("gpt-6.2-sol-mini", False),
        ("gpt-5.6-sol", True),
        ("gpt-image-2.6-sunburst", False),
        ("gpt-6-cyber", False),
        ("o3", False),
    ],
)
def test_parse_mainline_model(model_id, expected):
    assert (parse_mainline_model(model_id) is not None) is expected


def test_select_preferred_mainline_prefers_newest_undated_sol():
    preferred = select_preferred_mainline(
        [
            "gpt-6.1-sol",
            "gpt-6.2-astra",
            "gpt-6.2-sol-2026-11-17",
            "gpt-6.2-sol",
            "gpt-6-luna",
            "gpt-5.6-sol",
        ]
    )
    assert preferred == "gpt-6.2-sol"


def test_compare_detects_newer_mainline():
    result = compare_default_to_mainline(
        ["gpt-6.2-sol", "gpt-6.3-sol", "gpt-6.3-astra"],
        current_default="gpt-6.2-sol",
    )
    assert result.update_available is True
    assert result.preferred_mainline == "gpt-6.3-sol"


def test_compare_up_to_date():
    result = compare_default_to_mainline(
        ["gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6-luna"],
        current_default="gpt-6.2-sol",
    )
    assert result.update_available is False
    assert result.preferred_mainline == "gpt-6.2-sol"


def test_temperature_and_reasoning_helpers():
    assert is_gpt6_reasoning_model("gpt-6.2-sol")
    assert is_gpt6_reasoning_model("gpt-6.2-astra")
    assert not model_supports_temperature("gpt-6.2-sol")
    assert model_supports_temperature("gpt-4o")
    assert normalize_reasoning_effort("gpt-6.2-sol", "minimal") == "low"
    assert normalize_reasoning_effort("gpt-6.2-sol", "none") == "low"
    assert normalize_reasoning_effort("gpt-4o", "minimal") == "minimal"


def test_docs_markdown_extraction():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "check_default_openai_model",
        CHECK_SCRIPT,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    sample = """
    Choose [GPT-6.2 Sol](/api/docs/models/gpt-6.2-sol) or
    [GPT-6.2 Astra](/api/docs/models/gpt-6.2-astra.md). Also `gpt-5.6-sol`.
    """
    ids = module.fetch_model_ids_from_docs(sample)
    assert "gpt-6.2-sol" in ids
    assert "gpt-6.2-astra" in ids
    assert "gpt-5.6-sol" in ids


def test_check_script_with_fixture(tmp_path):
    fixture = tmp_path / "models.json"
    fixture.write_text(
        json.dumps(
            [
                "gpt-6.2-sol",
                "gpt-6.2-astra",
                "gpt-6-luna",
                "gpt-6.3-sol",
            ]
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(CHECK_SCRIPT),
            "--fixture",
            str(fixture),
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=_env_without_openai_key(),
    )
    assert completed.returncode == 1
    payload = json.loads(completed.stdout)
    assert payload["preferred_mainline"] == "gpt-6.3-sol"
    assert payload["update_available"] is True
    assert payload["current_default"] == DEFAULT_MODEL_NAME


def test_check_script_missing_api_key_exits_2():
    completed = subprocess.run(
        [sys.executable, str(CHECK_SCRIPT), "--json"],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=_env_without_openai_key(),
    )
    assert completed.returncode == 2
    assert "OPENAI_API_KEY" in completed.stderr


def test_check_script_empty_fixture_exits_2(tmp_path):
    fixture = tmp_path / "empty.json"
    fixture.write_text("[]", encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable,
            str(CHECK_SCRIPT),
            "--fixture",
            str(fixture),
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=_env_without_openai_key(),
    )
    assert completed.returncode == 2
    assert "No model ids collected" in completed.stderr


def test_check_script_up_to_date_exits_0(tmp_path):
    fixture = tmp_path / "models.json"
    fixture.write_text(
        json.dumps(["gpt-6.2-sol", "gpt-6.1-sol", "gpt-6.2-astra"]),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(CHECK_SCRIPT),
            "--fixture",
            str(fixture),
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=_env_without_openai_key(),
    )
    assert completed.returncode == 0
    payload = json.loads(completed.stdout)
    assert payload["update_available"] is False
