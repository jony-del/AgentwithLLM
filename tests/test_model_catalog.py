"""Dynamic model catalog: cache read/write, TTL, picker merge, static fallback."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from agent_core.model_catalog import (
    cached_dynamic_models,
    picker_spec_for_provider,
    refresh_dynamic_models,
)


def _seed_cache(home: Path, provider: str, models: list[list[str]], *, age_seconds: float = 0) -> Path:
    path = home / "cache" / f"models-{provider}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"models": models}), encoding="utf-8")
    if age_seconds:
        old = time.time() - age_seconds
        os.utime(path, (old, old))
    return path


def test_cached_dynamic_models_reads_fresh_cache(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("POLARIS_HOME", str(tmp_path))
    _seed_cache(tmp_path, "claude", [["claude-new-9", "claude-new-9"]])
    assert cached_dynamic_models("claude") == [("claude-new-9", "claude-new-9")]


def test_stale_or_invalid_cache_is_ignored(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("POLARIS_HOME", str(tmp_path))
    _seed_cache(tmp_path, "claude", [["claude-new-9", "claude-new-9"]], age_seconds=25 * 3600)
    assert cached_dynamic_models("claude") is None
    bad = tmp_path / "cache" / "models-claude.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("{not json", encoding="utf-8")
    assert cached_dynamic_models("claude") is None


def test_picker_merges_dynamic_first_and_dedups_static(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("POLARIS_HOME", str(tmp_path))
    _seed_cache(tmp_path, "claude", [["claude-opus-4-9", "claude-opus-4-9"], ["claude-opus-4-8", "claude-opus-4-8"]])
    spec = picker_spec_for_provider("claude")
    assert spec is not None
    models = [model for model, _label in spec.models]
    # Dynamic entries first; the static claude-opus-4-8 is not duplicated.
    assert models[0] == "claude-opus-4-9"
    assert models.count("claude-opus-4-8") == 1
    assert "claude-sonnet-4-6" in models  # static fallback rows remain


def test_picker_falls_back_to_static_without_cache(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("POLARIS_HOME", str(tmp_path))
    spec = picker_spec_for_provider("claude")
    assert spec is not None and spec.models[0][0] == "claude-opus-4-8"


def test_refresh_dynamic_models_uses_fetch_and_writes_cache(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("POLARIS_HOME", str(tmp_path))
    monkeypatch.setattr(
        "agent_core.model_catalog._fetch_provider_models",
        lambda provider: ["claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5-20251001"],
    )
    assert refresh_dynamic_models("claude") is True
    cached = cached_dynamic_models("claude")
    assert cached is not None and ("claude-sonnet-4-6", "claude-sonnet-4-6") in cached
    # Unknown providers / failed fetches never write a cache entry.
    assert refresh_dynamic_models("gemini") is False
    monkeypatch.setattr("agent_core.model_catalog._fetch_provider_models", lambda provider: None)
    assert refresh_dynamic_models("claude") is False
