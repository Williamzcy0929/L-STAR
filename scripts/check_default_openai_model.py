#!/usr/bin/env python3
"""Compare L-STAR's default OpenAI model to the latest Sol-tier mainline model.

Uses the OpenAI Models API when OPENAI_API_KEY is set. Optionally merges model
ids scraped from the official models markdown page for offline-friendly checks.

Exit codes:
  0  default is current (or --check-only with no update)
  1  newer Sol mainline detected (or current default is not Sol mainline)
  2  configuration / configuration error
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lstar.config import DEFAULT_MODEL_NAME  # noqa: E402
from lstar.model_policy import (  # noqa: E402
    compare_default_to_mainline,
    select_preferred_mainline,
)

MODELS_MARKDOWN_URL = "https://developers.openai.com/api/docs/models.md"
MODELS_ALL_MARKDOWN_URL = "https://developers.openai.com/api/docs/models/all.md"
MODELS_API_URL = "https://api.openai.com/v1/models"
_MODEL_ID_RE = re.compile(r"`(gpt-[a-z0-9][a-z0-9.\-]*)`")
_MODEL_PATH_RE = re.compile(r"/models/(gpt-[a-z0-9][a-z0-9.\-]*)")


def _http_get_json(url: str, api_key: str, timeout: float = 60.0) -> dict:
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "lstar-check-default-openai-model",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _http_get_text(url: str, timeout: float = 60.0) -> str:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "lstar-check-default-openai-model"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8")


def fetch_model_ids_from_api(api_key: str) -> List[str]:
    """Return model ids from GET /v1/models."""
    payload = _http_get_json(MODELS_API_URL, api_key=api_key)
    data = payload.get("data") or []
    return [str(item.get("id")) for item in data if item.get("id")]


def _extract_model_ids_from_markdown(text: str) -> Set[str]:
    """Extract gpt-* model ids from official docs markdown."""
    found: Set[str] = set(_MODEL_ID_RE.findall(text))
    for raw in _MODEL_PATH_RE.findall(text):
        model_id = raw[:-3] if raw.endswith(".md") else raw
        found.add(model_id)
    return found


def fetch_model_ids_from_docs(markdown: Optional[str] = None) -> List[str]:
    """Extract gpt-* ids from the official models markdown pages."""
    if markdown is not None:
        return sorted(_extract_model_ids_from_markdown(markdown))
    found: Set[str] = set()
    for url in (MODELS_MARKDOWN_URL, MODELS_ALL_MARKDOWN_URL):
        found.update(_extract_model_ids_from_markdown(_http_get_text(url)))
    return sorted(found)


def merge_model_ids(*groups: Iterable[str]) -> List[str]:
    merged: Set[str] = set()
    for group in groups:
        for model_id in group:
            if model_id:
                merged.add(str(model_id).strip())
    return sorted(merged)


def build_result_payload(result) -> dict:
    return {
        "current_default": result.current_default,
        "preferred_mainline": result.preferred_mainline,
        "is_current_mainline": result.is_current_mainline,
        "update_available": result.update_available,
        "mainline_candidates": list(result.mainline_candidates),
        "message": result.message,
        "single_source_of_truth": "lstar/config.py:DEFAULT_MODEL_NAME",
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check whether lstar.config.DEFAULT_MODEL_NAME matches the latest "
            "OpenAI Sol-tier mainline (go-to) model."
        )
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("OPENAI_API_KEY"),
        help="OpenAI API key (default: OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--docs-only",
        action="store_true",
        help="Use only the official models markdown page (no Models API).",
    )
    parser.add_argument(
        "--include-docs",
        action="store_true",
        help="Also merge model ids from the official models markdown page.",
    )
    parser.add_argument(
        "--model-id",
        action="append",
        default=[],
        help="Extra model id to include (repeatable; useful for offline tests).",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        help='JSON file with a list of model ids or {"data":[{"id":...}]}.',
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON.",
    )
    parser.add_argument(
        "--fail-on-update",
        action="store_true",
        default=True,
        help="Exit 1 when a newer mainline model is available (default).",
    )
    parser.add_argument(
        "--no-fail-on-update",
        action="store_false",
        dest="fail_on_update",
        help="Always exit 0 after a successful check.",
    )
    return parser.parse_args(argv)


def load_fixture(path: Path) -> List[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [str(item) for item in payload]
    if isinstance(payload, dict):
        if "model_ids" in payload:
            return [str(item) for item in payload["model_ids"]]
        data = payload.get("data") or []
        return [str(item.get("id")) for item in data if isinstance(item, dict) and item.get("id")]
    raise ValueError(f"Unsupported fixture format in {path}")


class CatalogConfigError(ValueError):
    """Raised for configuration problems that should exit with code 2."""


def collect_model_ids(args: argparse.Namespace) -> List[str]:
    groups: List[Sequence[str]] = []
    if args.fixture:
        groups.append(load_fixture(args.fixture))
    if args.model_id:
        groups.append(args.model_id)

    needs_remote = not groups or args.include_docs or args.docs_only
    if args.docs_only:
        groups.append(fetch_model_ids_from_docs())
    elif needs_remote:
        if args.api_key:
            groups.append(fetch_model_ids_from_api(args.api_key))
        elif not groups:
            raise CatalogConfigError(
                "OPENAI_API_KEY is required unless --fixture/--model-id/"
                "--docs-only is provided."
            )
        if args.include_docs:
            groups.append(fetch_model_ids_from_docs())

    model_ids = merge_model_ids(*groups)
    if not model_ids:
        raise CatalogConfigError("No model ids collected.")
    return model_ids


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        model_ids = collect_model_ids(args)
    except urllib.error.URLError as error:
        print(f"Failed to fetch model catalog: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Failed to load model catalog: {error}", file=sys.stderr)
        return 2

    result = compare_default_to_mainline(
        model_ids,
        current_default=DEFAULT_MODEL_NAME,
    )
    payload = build_result_payload(result)
    payload["preferred_from_catalog"] = select_preferred_mainline(model_ids)

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(result.message)
        print(f"Single source of truth: {payload['single_source_of_truth']}")
        print(f"Current default: {result.current_default}")
        print(f"Preferred Sol mainline: {result.preferred_mainline}")
        if result.mainline_candidates:
            preview = ", ".join(result.mainline_candidates[:8])
            print(f"Sol candidates: {preview}")

    if result.update_available and args.fail_on_update:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
