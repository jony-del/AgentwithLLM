"""FallbackProvider: transient failover, model overrides, definitive-error pass-through."""

from __future__ import annotations

from agent_core.models import LLMResult, LLMTransientError, Message, TokenUsage
from agent_core.providers.base import LLMProvider, ProviderCapabilities, ProviderConfig
from agent_core.providers.fallback import FallbackProvider
from agent_core.providers.fake import FakeProvider


class _FlakyProvider(LLMProvider):
    capabilities = ProviderCapabilities("explicit")

    def __init__(self, failures: int, label: str) -> None:
        self.failures = failures
        self.label = label
        self.calls = 0
        self.seen_model: str | None = None

    async def complete(self, messages, tools, config, stream=None, should_cancel=None, scope=None):
        self.calls += 1
        self.seen_model = config.model
        if self.calls <= self.failures:
            raise LLMTransientError(f"{self.label} unavailable")
        return LLMResult(f"ok from {self.label}", stop_reason="end",
                         usage=TokenUsage(input_tokens=1, output_tokens=1))


class _HardFailProvider(LLMProvider):
    async def complete(self, messages, tools, config, stream=None, should_cancel=None, scope=None):
        raise ValueError("definitive contract error")


async def test_fallback_recovers_after_transient_failure() -> None:
    log: list[tuple[str, str, str]] = []
    chain = FallbackProvider(
        [(_FlakyProvider(1, "primary"), None), (_FlakyProvider(0, "backup"), "gpt-test")],
        on_fallback=lambda src, dst, err: log.append((src, dst, err)),
    )
    result = await chain.complete([Message("user", "hi")], [], ProviderConfig(model="m0"))
    assert result.content == "ok from backup"
    assert log and "_FlakyProvider" in log[0][0] and "_FlakyProvider" in log[0][1]
    assert "primary unavailable" in log[0][2]


async def test_fallback_propagates_model_override_per_leg() -> None:
    backup = _FlakyProvider(0, "backup")
    chain = FallbackProvider([(_FlakyProvider(1, "primary"), None), (backup, "leg-model")])
    result = await chain.complete([Message("user", "hi")], [], ProviderConfig(model="m0"))
    assert result.content == "ok from backup"
    assert backup.seen_model == "leg-model"


async def test_definitive_errors_never_fail_over() -> None:
    backup = _FlakyProvider(0, "backup")
    chain = FallbackProvider([(_HardFailProvider(), None), (backup, None)])
    try:
        await chain.complete([Message("user", "hi")], [], ProviderConfig(model="m0"))
        raise AssertionError("definitive error must propagate")
    except ValueError:
        pass
    assert backup.calls == 0


async def test_all_transient_legs_exhausted_raises_last() -> None:
    chain = FallbackProvider([(_FlakyProvider(9, "a"), None), (_FlakyProvider(9, "b"), None)])
    try:
        await chain.complete([Message("user", "hi")], [], ProviderConfig(model="m0"))
        raise AssertionError("expected exhaustion")
    except LLMTransientError as exc:
        assert "b unavailable" in str(exc)


async def test_single_leg_and_fake_provider_passthrough() -> None:
    chain = FallbackProvider([(FakeProvider(), None)])
    result = await chain.complete([Message("user", "hi")], [], ProviderConfig(model="m0"))
    assert "hi" in result.content
    assert chain.describe() == "FakeProvider"
