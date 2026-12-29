"""Prompt-cache stability: usage parsing telemetry + payload prefix regression."""

from __future__ import annotations

from pathlib import Path

from agent_core.models import Message
from agent_core.providers.fake import FakeProvider
from agent_core.providers.openai_compat import _parse_chat_usage
from agent_core.providers.openai_responses import OpenAIResponsesProvider
from agent_core.react import ReActAgent, ReActConfig


def test_openai_compat_usage_splits_cached_tokens() -> None:
    usage = _parse_chat_usage(
        {
            "prompt_tokens": 1000,
            "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 800},
        }
    )
    # OpenAI counts the cached prefix inside prompt_tokens; split it so
    # context_tokens (input + cache read) is exact and the hit is visible.
    assert usage.input_tokens == 200
    assert usage.cache_read_input_tokens == 800
    assert usage.output_tokens == 50
    assert usage.context_tokens == 1000


def test_openai_compat_usage_handles_missing_or_excessive_cache() -> None:
    usage = _parse_chat_usage({"prompt_tokens": 100, "completion_tokens": 5})
    assert usage.input_tokens == 100
    assert usage.cache_read_input_tokens == 0
    clamped = _parse_chat_usage(
        {
            "prompt_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 500},
        }
    )
    assert clamped.cache_read_input_tokens == 100
    assert clamped.input_tokens == 0
    assert clamped.context_tokens == 100


def test_openai_responses_usage_splits_cached_tokens() -> None:
    usage = OpenAIResponsesProvider._parse_usage(
        {
            "input_tokens": 2000,
            "output_tokens": 80,
            "input_tokens_details": {"cached_tokens": 1500},
        }
    )
    assert usage is not None
    assert usage.input_tokens == 500
    assert usage.cache_read_input_tokens == 1500
    assert usage.context_tokens == 2000
    assert OpenAIResponsesProvider._parse_usage(None) is None
    assert OpenAIResponsesProvider._parse_usage("junk") is None


class _SpyProvider(FakeProvider):
    """Records the exact payload (role, content) sent at every completion call."""

    def __init__(self) -> None:
        super().__init__()
        self.payloads: list[list[tuple[str, str]]] = []

    async def complete(self, messages, tools, config, stream=None, should_cancel=None, scope=None):
        self.payloads.append([(message.role, message.content) for message in messages])
        return await super().complete(
            messages, tools, config, stream, should_cancel=should_cancel, scope=scope
        )


async def test_multi_turn_payloads_are_prefix_stable(tmp_path: Path) -> None:
    provider = _SpyProvider()
    agent = ReActAgent(provider, ReActConfig(run_dir=str(tmp_path)))
    # "tool: ..." makes FakeProvider issue a tool call; the (unknown) tool produces
    # an error observation, and the next turn answers finally -> two completions.
    result = await agent.run("please run tool: nonexistent_probe for me")
    assert provider.calls >= 2
    first, second = provider.payloads[0], provider.payloads[-1]
    # Codex cache discipline: every earlier payload is an exact prefix of the next.
    assert len(second) > len(first)
    assert second[: len(first)] == first
    assert result.messages


def test_task_state_refresh_appends_instead_of_rewriting(tmp_path: Path) -> None:
    agent = ReActAgent(FakeProvider(), ReActConfig(run_dir=str(tmp_path)))

    class _Task:
        def __init__(self) -> None:
            self.state = "step 1: pending"

        def context(self) -> str:
            return f"TASK STATE\n{self.state}"

    task = _Task()
    agent.session.task_run = task
    messages = [
        Message("system", "system prompt"),
        Message("user", "the actual task"),
    ]
    agent._refresh_task_context(messages)
    baseline = [(m.role, m.content) for m in messages]
    assert any(m.metadata.get("task_state") for m in messages)

    # Unchanged state: the refresh is a no-op, history stays byte-identical.
    agent._refresh_task_context(messages)
    assert [(m.role, m.content) for m in messages] == baseline

    # Simulate conversation growth, then a real plan change.
    messages.append(Message("assistant", "working on it"))
    messages.append(Message("tool", "observation"))
    task.state = "step 1: done\nstep 2: pending"
    agent._refresh_task_context(messages)

    # The previously sent prefix is untouched; the fresh state lives at the tail.
    assert [(m.role, m.content) for m in messages][: len(baseline) + 2] == (
        baseline + [("assistant", "working on it"), ("tool", "observation")]
    )
    states = [m for m in messages if m.metadata.get("task_state")]
    assert len(states) == 2
    assert states[0].metadata.get("superseded") is True
    assert states[0].metadata.get("pinned") is False
    assert states[-1].content != states[0].content
    assert states[-1] is messages[-1]
    assert states[-1].metadata.get("pinned") is True


async def test_cache_stats_event_written_per_turn(tmp_path: Path) -> None:
    import json

    provider = _SpyProvider()
    agent = ReActAgent(provider, ReActConfig(run_dir=str(tmp_path)))
    await agent.run("hello cache stats")
    records = [
        json.loads(line)
        for line in agent.logger.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    events = [record for record in records if record.get("event") == "cache_stats"]
    assert events, "expected at least one cache_stats event in the run journal"
    sample = events[-1]
    assert set(sample) >= {
        "input_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
        "context_tokens",
    }
