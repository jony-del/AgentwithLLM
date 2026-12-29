"""Pricing table, cost estimation, /cost command, and the run-journal cost event."""

from __future__ import annotations

import json
from pathlib import Path

from agent_core.pricing import estimate_cost, format_usd, price_for_model
from agent_core.providers.fake import FakeProvider
from agent_core.react import ReActAgent, ReActConfig


def test_price_for_model_matches_families_and_overrides() -> None:
    assert price_for_model("claude-opus-4-8") == (15e-6, 75e-6)
    assert price_for_model("claude-sonnet-4-6") == (3e-6, 15e-6)
    assert price_for_model("claude-haiku-4-5-20251001") == (1e-6, 5e-6)
    assert price_for_model("totally-unknown-model") is None
    overrides = {"opus-4": (2e-6, 8e-6)}
    assert price_for_model("claude-opus-4-8", overrides) == (2e-6, 8e-6)
    assert price_for_model("claude-opus-4-8", {"bogus": "x"}) == (15e-6, 75e-6)


def test_estimate_cost_includes_cache_factor_and_unknown_is_none() -> None:
    cost = estimate_cost(
        input_tokens=1_000_000,
        output_tokens=100_000,
        cache_read_tokens=1_000_000,
        cache_creation_tokens=0,
        model="claude-opus-4-8",
    )
    # 15 + 7.5 + 1.5 (cache read at 0.1x input)
    assert cost == 15.0 + 7.5 + 1.5
    assert estimate_cost(input_tokens=1, output_tokens=1, model="unknown") is None


def test_format_usd() -> None:
    assert format_usd(0.0023) == "$0.0023"
    assert format_usd(1.234) == "$1.23"


async def test_run_journal_records_estimated_cost(tmp_path: Path) -> None:
    agent = ReActAgent(FakeProvider(), ReActConfig(run_dir=str(tmp_path)))
    await agent.run("hello")
    records = [
        json.loads(line)
        for line in agent.logger.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    final = [record for record in records if record.get("event") == "final"]
    assert final, "expected a final event"
    # FakeProvider reports usage; the default model is priced, so cost is recorded.
    assert "estimated_cost_usd" in final[-1]
    assert final[-1]["estimated_cost_usd"] > 0


async def test_estimated_session_cost_uses_accumulators(tmp_path: Path) -> None:
    agent = ReActAgent(FakeProvider(), ReActConfig(run_dir=str(tmp_path)))
    agent._session_input_tokens = 1_000_000
    agent._session_output_tokens = 100_000
    agent._session_cache_read_tokens = 1_000_000
    agent._session_cache_creation_tokens = 0
    cost = agent.estimated_session_cost()
    assert cost == 15.0 + 7.5 + 1.5
