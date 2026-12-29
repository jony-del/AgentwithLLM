"""Selectable model catalog for the interactive ``/model`` picker.

Dependency-light: it pulls provider-local effort capability helpers so the picker and
providers never disagree about which effort levels a model accepts. The model lists here
are user-facing menus — full model ids paired with short human labels — selected by the
explicit provider, never inferred from a model id.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from agent_core.model_validation import CLAUDE_PROVIDER, OPENAI_PROVIDER
from agent_core.providers.claude import ALL_EFFORT_LEVELS, available_efforts
from agent_core.providers.openai_capabilities import OPENAI_MODEL_EFFORT_OPTIONS, capabilities_for_responses_model

__all__ = [
    "ALL_EFFORT_LEVELS",
    "OPENAI_SELECTABLE_MODELS",
    "PickerSpec",
    "SELECTABLE_MODELS",
    "available_efforts",
    "openai_available_efforts",
    "picker_spec_for_provider",
]


@dataclass(frozen=True, slots=True)
class PickerSpec:
    """Provider-specific model picker data, normalized for terminal/UI code."""

    title: str
    help_text: str
    models: tuple[tuple[str, str], ...]
    efforts_fn: Callable[[str], tuple[str, ...]]
    known_families: str


# (model id, short label). Order strongest/most-capable → fastest, which is the order
# the picker lists them top → bottom.
SELECTABLE_MODELS: tuple[tuple[str, str], ...] = (
    ("claude-opus-4-8", "Opus 4.8 — 1M context, most capable"),
    ("claude-opus-4-7", "Opus 4.7 — prior Opus"),
    ("claude-sonnet-4-6", "Sonnet 4.6 — balanced"),
    ("claude-fable-5", "Fable 5 — 1M context"),
    ("claude-haiku-4-5-20251001", "Haiku 4.5 — fast / debug"),
)


def openai_available_efforts(model: str) -> tuple[str, ...]:
    """Effort levels the OpenAI Responses provider actually accepts for ``model``."""

    return capabilities_for_responses_model(model).reasoning_efforts


def _openai_label(model: str, efforts: tuple[str, ...]) -> str:
    if not efforts:
        return f"{model} — no reasoning effort"
    return f"{model} — efforts: {', '.join(efforts)}"


OPENAI_SELECTABLE_MODELS: tuple[tuple[str, str], ...] = tuple(
    (model, _openai_label(model, efforts)) for model, efforts in OPENAI_MODEL_EFFORT_OPTIONS.items()
)

_CLAUDE_PICKER_SPEC = PickerSpec(
    title="Select a Claude model and reasoning effort",
    help_text="↑/↓ model · ←/→ effort · Enter confirm · Esc cancel",
    models=SELECTABLE_MODELS,
    efforts_fn=available_efforts,
    known_families="claude-opus-4-8, claude-sonnet-4-6, claude-haiku-4-5-*, claude-fable-5",
)

_OPENAI_PICKER_SPEC = PickerSpec(
    title="Select an OpenAI Responses model and reasoning effort",
    help_text="↑/↓ model · ←/→ effort · Enter confirm · Esc cancel",
    models=OPENAI_SELECTABLE_MODELS,
    efforts_fn=openai_available_efforts,
    known_families=", ".join(model for model, _ in OPENAI_SELECTABLE_MODELS[:8]) + ", ...",
)


def picker_spec_for_provider(provider: str) -> PickerSpec | None:
    """Return picker data for an explicitly selected provider, if supported.

    A fresh dynamic cache (populated by :func:`refresh_dynamic_models`) takes
    priority over the static table — newly released models become selectable
    without a code change. Stale/missing caches fall back to the static table.
    """
    static = _CLAUDE_PICKER_SPEC if provider == CLAUDE_PROVIDER else (
        _OPENAI_PICKER_SPEC if provider == OPENAI_PROVIDER else None
    )
    if static is None:
        return None
    dynamic = cached_dynamic_models(provider)
    if not dynamic:
        return static
    dynamic_ids = {model for model, _label in dynamic}
    merged = tuple(dynamic) + tuple(item for item in static.models if item[0] not in dynamic_ids)
    return replace(static, models=merged)


# --- dynamic model discovery (provider /models endpoint + 24h disk cache) ----

_DYNAMIC_CACHE_TTL_SECONDS = 24 * 3600


def _dynamic_cache_path(provider: str) -> Path:
    import os

    root = Path(os.environ.get("POLARIS_HOME", str(Path.home() / ".polaris")))
    return root / "cache" / f"models-{provider}.json"


def cached_dynamic_models(provider: str) -> list[tuple[str, str]] | None:
    """Read the cached provider model list, or None when missing/stale/invalid."""
    import json
    import time

    path = _dynamic_cache_path(provider)
    try:
        if time.time() - path.stat().st_mtime > _DYNAMIC_CACHE_TTL_SECONDS:
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError):
        return None
    models = value.get("models")
    if not isinstance(models, list) or not models:
        return None
    result = [(str(item[0]), str(item[1])) for item in models if isinstance(item, list) and len(item) == 2]
    return result or None


def _fetch_provider_models(provider: str) -> list[str] | None:
    """GET the provider's model-list endpoint; None on any failure (best-effort)."""
    try:
        import httpx

        from agent_core import credentials

        if provider == CLAUDE_PROVIDER:
            key = credentials.provider_credential("claude")
            if not key:
                return None
            import os

            base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
            response = httpx.get(
                f"{base}/v1/models",
                headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                timeout=5.0,
            )
            response.raise_for_status()
            payload = response.json()
            return sorted(str(item["id"]) for item in payload.get("data", []) if item.get("id"))
        if provider == OPENAI_PROVIDER:
            key = credentials.provider_credential("openai")
            if not key:
                return None
            import os

            base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
            response = httpx.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=5.0)
            response.raise_for_status()
            payload = response.json()
            return sorted(str(item["id"]) for item in payload.get("data", []) if item.get("id"))
    except Exception:  # noqa: BLE001 - discovery is strictly best-effort
        return None
    return None


def refresh_dynamic_models(provider: str) -> bool:
    """Refresh the on-disk model cache for ``provider``; False on any failure."""
    import json

    if provider not in {CLAUDE_PROVIDER, OPENAI_PROVIDER}:
        return False
    ids = _fetch_provider_models(provider)
    if not ids:
        return False
    if provider == CLAUDE_PROVIDER:
        efforts_fn = available_efforts
    else:
        efforts_fn = openai_available_efforts
    models = [(model_id, model_id) for model_id in ids if efforts_fn(model_id)]
    if not models:
        return False
    path = _dynamic_cache_path(provider)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"models": models}, indent=1), encoding="utf-8")
        temporary.replace(path)
        return True
    except OSError:
        return False
