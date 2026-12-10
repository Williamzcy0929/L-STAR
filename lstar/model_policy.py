"""Policy for selecting L-STAR's default OpenAI mainline (go-to) model.

L-STAR tracks OpenAI's Sol-tier everyday / go-to mainline model, not the Astra
flagship, Luna efficiency tier, Terra visual tier, or specialized models.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

from lstar.config import DEFAULT_MODEL_NAME

MAINLINE_TIER = "sol"

# Specialty / non-default tokens that must never be chosen as the package default.
EXCLUDED_MAINLINE_TOKENS = frozenset(
    {
        "astra",
        "terra",
        "luna",
        "mini",
        "nano",
        "preview",
        "pro",
        "cyber",
        "image",
        "realtime",
        "audio",
        "transcribe",
        "whisper",
        "oss",
        "moderation",
        "embedding",
        "rosalind",
        "instruct",
        "codex",
        "base",
        "chat",
        "latest",
    }
)

# gpt-<major>[.<minor>]-sol[ -<YYYY-MM-DD> ]
_MAINLINE_RE = re.compile(
    r"^gpt-(?P<major>\d+)(?:\.(?P<minor>\d+))?-" r"sol(?:-(?P<date>\d{4}-\d{2}-\d{2}))?$"
)


@dataclass(frozen=True)
class MainlineModel:
    """Parsed OpenAI Sol-tier mainline model identifier."""

    model_id: str
    major: int
    minor: int
    dated: bool

    @property
    def version(self) -> Tuple[int, int]:
        return (self.major, self.minor)

    @property
    def sort_key(self) -> Tuple[int, int, int, str]:
        # Prefer higher version, then the undated alias, then lexical id.
        return (self.major, self.minor, 0 if not self.dated else 1, self.model_id)


def parse_mainline_model(model_id: str) -> Optional[MainlineModel]:
    """Return a MainlineModel when model_id is an eligible Sol mainline id."""
    if not model_id or not isinstance(model_id, str):
        return None
    normalized = model_id.strip().lower()
    match = _MAINLINE_RE.match(normalized)
    if not match:
        return None
    for token in re.split(r"[^a-z0-9]+", normalized):
        if token in EXCLUDED_MAINLINE_TOKENS:
            return None
    minor = match.group("minor")
    return MainlineModel(
        model_id=normalized,
        major=int(match.group("major")),
        minor=int(minor) if minor is not None else 0,
        dated=match.group("date") is not None,
    )


def iter_mainline_models(model_ids: Iterable[str]) -> Sequence[MainlineModel]:
    """Filter and parse candidate Sol mainline models from a model id list."""
    found = []
    seen = set()
    for model_id in model_ids:
        parsed = parse_mainline_model(model_id)
        if parsed is None or parsed.model_id in seen:
            continue
        seen.add(parsed.model_id)
        found.append(parsed)
    return tuple(sorted(found, key=lambda item: item.sort_key, reverse=True))


def select_preferred_mainline(model_ids: Iterable[str]) -> Optional[str]:
    """Choose the newest undated Sol mainline id, else newest dated snapshot."""
    candidates = list(iter_mainline_models(model_ids))
    if not candidates:
        return None
    undated = [item for item in candidates if not item.dated]
    if undated:
        return undated[0].model_id
    return candidates[0].model_id


@dataclass(frozen=True)
class MainlineCheckResult:
    """Outcome of comparing the configured default to available mainline models."""

    current_default: str
    preferred_mainline: Optional[str]
    is_current_mainline: bool
    update_available: bool
    mainline_candidates: Tuple[str, ...]
    message: str


def compare_default_to_mainline(
    available_model_ids: Iterable[str],
    current_default: str = DEFAULT_MODEL_NAME,
) -> MainlineCheckResult:
    """Compare DEFAULT_MODEL_NAME against Sol-tier candidates from a model list."""
    candidates = iter_mainline_models(available_model_ids)
    candidate_ids = tuple(item.model_id for item in candidates)
    preferred = select_preferred_mainline(available_model_ids)
    current_parsed = parse_mainline_model(current_default)
    is_current_mainline = current_parsed is not None and not current_parsed.dated

    if preferred is None:
        return MainlineCheckResult(
            current_default=current_default,
            preferred_mainline=None,
            is_current_mainline=is_current_mainline,
            update_available=False,
            mainline_candidates=candidate_ids,
            message=(
                "No Sol-tier mainline candidates matched the policy "
                f"(current default: {current_default})."
            ),
        )

    preferred_parsed = parse_mainline_model(preferred)
    assert preferred_parsed is not None

    if current_parsed is None:
        return MainlineCheckResult(
            current_default=current_default,
            preferred_mainline=preferred,
            is_current_mainline=False,
            update_available=True,
            mainline_candidates=candidate_ids,
            message=(
                f"Current default {current_default!r} is not a Sol mainline id; "
                f"preferred mainline is {preferred!r}."
            ),
        )

    if preferred_parsed.version > current_parsed.version:
        update_available = True
        message = (
            f"Newer Sol mainline available: {preferred!r} "
            f"(current default: {current_default!r})."
        )
    elif (
        preferred_parsed.version == current_parsed.version
        and current_parsed.dated
        and not preferred_parsed.dated
        and preferred != current_default
    ):
        update_available = True
        message = (
            f"Prefer the undated Sol alias {preferred!r} "
            f"over dated default {current_default!r}."
        )
    elif preferred == current_default:
        update_available = False
        message = f"Default mainline model is up to date: {current_default!r}."
    else:
        update_available = False
        message = (
            f"Default {current_default!r} is on the latest Sol version "
            f"({preferred_parsed.major}.{preferred_parsed.minor}); "
            f"catalog preferred alias is {preferred!r}."
        )

    return MainlineCheckResult(
        current_default=current_default,
        preferred_mainline=preferred,
        is_current_mainline=is_current_mainline,
        update_available=update_available,
        mainline_candidates=candidate_ids,
        message=message,
    )
