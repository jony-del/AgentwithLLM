"""Per-model USD pricing for session cost estimates.

Defaults cover the bundled model families (substring-matched, most specific
first); ``[pricing]`` in agent.toml overrides per model id with per-token USD
``[input, output]``. Cache tokens follow Anthropic billing shape: cache reads at
0.1x input, cache writes at 1.25x input. Everything is an *estimate* — the
provider invoice is the source of truth, and unknown models report tokens-only.
"""

from __future__ import annotations

from typing import Any

# (model id substring, (input USD/token, output USD/token)) — most specific first.
DEFAULT_PRICES: tuple[tuple[str, tuple[float, float]], ...] = (
    ("opus-4", (15e-6, 75e-6)),
    ("fable-5", (15e-6, 75e-6)),
    ("mythos-5", (15e-6, 75e-6)),
    ("sonnet-4", (3e-6, 15e-6)),
    ("haiku-4", (1e-6, 5e-6)),
    ("gpt-5.2", (1.75e-6, 14e-6)),
    ("gpt-5", (1.25e-6, 10e-6)),
)

CACHE_READ_INPUT_FACTOR = 0.1
CACHE_WRITE_INPUT_FACTOR = 1.25


def price_for_model(
    model: str, overrides: dict[str, Any] | None = None
) -> tuple[float, float] | None:
    """(input, output) USD per token for ``model``; None when unpriced."""
    name = (model or "").lower()
    if overrides:
        for key, value in overrides.items():
            if str(key).lower() in name:
                try:
                    input_price, output_price = float(value[0]), float(value[1])
                except (TypeError, ValueError, IndexError):
                    continue
                return input_price, output_price
    for marker, prices in DEFAULT_PRICES:
        if marker in name:
            return prices
    return None


def estimate_cost(
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
    model: str,
    overrides: dict[str, Any] | None = None,
) -> float | None:
    """Estimated USD for one usage aggregate; None when the model is unpriced."""
    prices = price_for_model(model, overrides)
    if prices is None:
        return None
    input_price, output_price = prices
    return (
        input_tokens * input_price
        + output_tokens * output_price
        + cache_read_tokens * input_price * CACHE_READ_INPUT_FACTOR
        + cache_creation_tokens * input_price * CACHE_WRITE_INPUT_FACTOR
    )


def load_price_overrides(config_file: str = "agent.toml") -> dict[str, Any]:
    """Read the ``[pricing]`` table (model id -> [input, output] USD per token)."""
    from agent_core.config import load_agent_toml

    table = load_agent_toml(config_file).get("pricing")
    if not isinstance(table, dict):
        return {}
    return {str(key): value for key, value in table.items()}


def format_usd(cost: float) -> str:
    """Compact human rendering of a USD estimate."""
    if cost < 0.01:
        return f"${cost:.4f}"
    return f"${cost:.2f}"
