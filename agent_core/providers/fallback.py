"""Ordered cross-provider failover for transient failures.

Each leg is a provider plus an optional model override (a Claude model id means
nothing to an OpenAI-compatible endpoint). Failover happens only on
``LLMTransientError`` (connection errors, retryable 5xx/429 after the provider's
own bounded retries): a definitive 4xx or context overflow would fail identically
on the next leg, and a mid-stream partial answer is never retried by any provider,
so the chain can never duplicate output. Every hop is logged via ``on_fallback``
so silent degradation is observable.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

from agent_core.models import LLMResult, LLMTransientError, Message
from agent_core.providers.base import LLMProvider, ProviderConfig, StreamHandler


class FallbackProvider(LLMProvider):
    """Try provider legs in order, failing over on transient errors only."""

    def __init__(
        self,
        legs: list[tuple[LLMProvider, str | None]],
        *,
        on_fallback: Callable[[str, str, str], None] | None = None,
    ) -> None:
        if not legs:
            raise ValueError("FallbackProvider requires at least one provider leg")
        self.legs = list(legs)
        self.on_fallback = on_fallback
        primary = self.legs[0][0]
        self.capabilities = getattr(primary, "capabilities", None)

    def describe(self) -> str:
        """Human-readable chain for logs/UI."""
        return " -> ".join(
            type(provider).__name__ + (f"({model})" if model else "")
            for provider, model in self.legs
        )

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        config: ProviderConfig,
        stream: StreamHandler | None = None,
        should_cancel=None,
        scope=None,
    ) -> LLMResult:
        for index, (provider, model_override) in enumerate(self.legs):
            leg_config = replace(config, model=model_override) if model_override else config
            try:
                return await provider.complete(
                    messages, tools, leg_config, stream=stream, should_cancel=should_cancel, scope=scope
                )
            except LLMTransientError as exc:
                if index + 1 >= len(self.legs):
                    raise
                if self.on_fallback is not None:
                    following = self.legs[index + 1][0]
                    self.on_fallback(type(provider).__name__, type(following).__name__, str(exc)[:200])
        raise RuntimeError("unreachable: fallback chain exhausted without raising")
