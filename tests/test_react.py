import asyncio
from pathlib import Path

import pytest

from agent_core.hooks import HookContext, HookPipeline, HookResult
from agent_core.memory import MemoryConfig
from agent_core.models import LLMContextTooLongError, LLMResult, Message, ToolCall, ToolResult, ToolRisk
from agent_core.providers.fake import FakeProvider
from agent_core.providers.base import ProviderCapabilities
from agent_core import tokens
from agent_core.react import ReActAgent, ReActConfig
from agent_core.storage import JSONLRunLogger
from agent_core.tools.base import ConcurrencySpec, ExecutionSafety, Tool
from agent_core.tools.registry import ToolRegistry
from agent_core.ui import AgentUI


class RejectEchoHook:
    def before_tool(self, tool_call: ToolCall) -> HookResult:
        if tool_call.name == "echo":
            return HookResult(allowed=False, reason="blocked")
        return HookResult()


class ToolIdProvider:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, messages, tools, config, stream=None, should_cancel=None) -> LLMResult:
        self.calls += 1
        if self.calls == 1:
            return LLMResult(
                "Calling echo",
                tool_calls=[ToolCall("echo", {"text": "hello"}, id="toolu_123")],
                stop_reason="tool_use",
            )
        return LLMResult("done", stop_reason="end")


class MultiToolProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.second_turn_messages = []

    async def complete(self, messages, tools, config, stream=None, should_cancel=None) -> LLMResult:
        self.calls += 1
        if self.calls == 1:
            return LLMResult(
                "Calling tools",
                tool_calls=[
                    ToolCall("echo", {"text": "first"}, id="toolu_1"),
                    ToolCall("echo", {"text": "second"}, id="toolu_2"),
                ],
                stop_reason="tool_use",
            )
        self.second_turn_messages = list(messages)
        return LLMResult("done", stop_reason="end")


class _CaptureSystemProvider:
    def __init__(self) -> None:
        self.messages = []

    async def complete(self, messages, tools, config, stream=None, should_cancel=None) -> LLMResult:
        self.messages = list(messages)
        return LLMResult("plan ready", stop_reason="end")


class _EarlySignalTool(Tool):
    name = "early_signal"
    description = "Signal deterministic execution during a provider stream."
    input_schema = {"type": "object", "properties": {}}
    risk = ToolRisk.READ
    execution_safety = ExecutionSafety.SPECULATIVE_SAFE

    def __init__(self, completed: asyncio.Event) -> None:
        self.completed = completed
        self.calls = 0

    def concurrency_spec(self, arguments: dict) -> ConcurrencySpec:
        return ConcurrencySpec()

    async def run(self, arguments: dict) -> ToolResult:
        self.calls += 1
        self.completed.set()
        return ToolResult(self.name, "completed during stream")


class _StreamingOverlapProvider:
    capabilities = ProviderCapabilities("explicit")

    def __init__(self, tool_completed: asyncio.Event) -> None:
        self.tool_completed = tool_completed
        self.calls = 0
        self.observed_overlap = False

    async def complete(self, messages, tools, config, stream=None, should_cancel=None) -> LLMResult:
        self.calls += 1
        if self.calls == 1:
            call = ToolCall("early_signal", {}, id="toolu_early")
            assert stream is not None
            stream.on_tool_call_complete(call, ordinal=0)
            await asyncio.wait_for(self.tool_completed.wait(), timeout=1)
            self.observed_overlap = True
            return LLMResult("working", tool_calls=[call], stop_reason="tool_use")
        return LLMResult("done", stop_reason="end")


class _UndeclaredBoundaryProvider:
    """Legacy callback support must not grant speculative admission."""

    def __init__(self, tool_completed: asyncio.Event) -> None:
        self.tool_completed = tool_completed
        self.calls = 0
        self.observed_overlap = False

    async def complete(self, messages, tools, config, stream=None, should_cancel=None) -> LLMResult:
        self.calls += 1
        if self.calls == 1:
            call = ToolCall("early_signal", {}, id="toolu_terminal")
            assert stream is not None
            stream.on_tool_call_complete(call, ordinal=0)
            await asyncio.sleep(0.03)
            self.observed_overlap = self.tool_completed.is_set()
            return LLMResult("working", tool_calls=[call], stop_reason="tool_use")
        return LLMResult("done", stop_reason="end")


class _CancellableEarlyTool(Tool):
    name = "cancellable_early"
    description = "Wait until the surrounding provider stream fails."
    input_schema = {"type": "object", "properties": {}}
    risk = ToolRisk.READ
    execution_safety = ExecutionSafety.SPECULATIVE_SAFE
    safely_cancellable = True

    def __init__(self, started: asyncio.Event, cancelled: asyncio.Event) -> None:
        self.started = started
        self.cancelled = cancelled

    def concurrency_spec(self, arguments: dict) -> ConcurrencySpec:
        return ConcurrencySpec()

    async def run(self, arguments: dict) -> ToolResult:
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.cancelled.set()
        return ToolResult(self.name, "unexpected completion")


class _FailingAfterToolProvider:
    capabilities = ProviderCapabilities("explicit")

    def __init__(self, tool_started: asyncio.Event) -> None:
        self.tool_started = tool_started

    async def complete(self, messages, tools, config, stream=None, should_cancel=None) -> LLMResult:
        call = ToolCall("cancellable_early", {}, id="toolu_cancel")
        assert stream is not None
        stream.on_tool_call_complete(call, ordinal=0)
        await asyncio.wait_for(self.tool_started.wait(), timeout=1)
        raise RuntimeError("stream failed")


async def test_react_returns_final_answer_without_tools(tmp_path: Path) -> None:
    logger = JSONLRunLogger(tmp_path)
    agent = ReActAgent(FakeProvider(), ReActConfig(run_dir=str(tmp_path)), logger=logger)
    result = await agent.run("hello")
    assert "Final answer" in result.answer
    assert logger.path.exists()


async def test_react_executes_complete_tool_call_before_stream_returns(tmp_path: Path) -> None:
    completed = asyncio.Event()
    provider = _StreamingOverlapProvider(completed)
    tool = _EarlySignalTool(completed)
    registry = ToolRegistry()
    registry.register(tool)
    agent = ReActAgent(
        provider,
        ReActConfig(
            run_dir=str(tmp_path),
            session_dir="",
            permission="auto",
            memory=MemoryConfig(enabled=False),
            project_instructions=False,
            git_context=False,
        ),
        tools=registry,
    )

    result = await agent.run("run early")

    assert result.answer == "done"
    assert provider.observed_overlap
    assert tool.calls == 1
    assistant = next(message for message in result.messages if message.metadata.get("tool_calls"))
    tool_message = next(message for message in result.messages if message.role == "tool")
    assert tool_message.metadata["tool_call_id"] == assistant.metadata["tool_calls"][0]["id"]


async def test_undeclared_provider_boundary_degrades_to_terminal_only(tmp_path: Path) -> None:
    completed = asyncio.Event()
    provider = _UndeclaredBoundaryProvider(completed)
    tool = _EarlySignalTool(completed)
    registry = ToolRegistry()
    registry.register(tool)
    agent = ReActAgent(
        provider,
        ReActConfig(
            run_dir=str(tmp_path),
            session_dir="",
            permission="auto",
            memory=MemoryConfig(enabled=False),
            project_instructions=False,
            git_context=False,
        ),
        tools=registry,
    )

    result = await agent.run("run after terminal response")

    assert result.answer == "done"
    assert provider.observed_overlap is False
    assert tool.calls == 1


async def test_react_cleans_up_early_tool_when_provider_stream_fails(tmp_path: Path) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()
    registry = ToolRegistry()
    registry.register(_CancellableEarlyTool(started, cancelled))
    agent = ReActAgent(
        _FailingAfterToolProvider(started),
        ReActConfig(
            run_dir=str(tmp_path),
            session_dir="",
            permission="auto",
            memory=MemoryConfig(enabled=False),
            project_instructions=False,
            git_context=False,
        ),
        workspace=tmp_path,
        tools=registry,
    )

    with pytest.raises(RuntimeError, match="stream failed"):
        await asyncio.wait_for(agent.run("fail after tool"), timeout=2)

    assert cancelled.is_set()


async def test_plan_mode_injects_strict_read_only_guidance(tmp_path: Path) -> None:
    provider = _CaptureSystemProvider()
    agent = ReActAgent(
        provider,
        ReActConfig(
            run_dir=str(tmp_path),
            session_dir="",
            permission="plan",
            memory=MemoryConfig(enabled=False),
            project_instructions=False,
            git_context=False,
        ),
    )
    await agent.run("investigate")
    assert "Plan mode is active" in provider.messages[0].content
    assert "Do not edit files" in provider.messages[0].content


async def test_react_executes_demo_tool(tmp_path: Path) -> None:
    logger = JSONLRunLogger(tmp_path)
    agent = ReActAgent(FakeProvider(), ReActConfig(run_dir=str(tmp_path), permission="auto"), logger=logger)
    result = await agent.run("please use tool: echo")
    assert "observation" in result.answer
    assert "echo:" in result.answer


async def test_run_stops_when_cancelled(tmp_path: Path) -> None:
    logger = JSONLRunLogger(tmp_path)
    agent = ReActAgent(FakeProvider(), ReActConfig(run_dir=str(tmp_path)), logger=logger)
    result = await agent.run("please use tool: echo", should_cancel=lambda: True)
    assert "interrupt" in result.answer.lower()
    assert result.steps == 0


async def test_run_stops_when_provider_gate_sees_cancel(tmp_path: Path) -> None:
    calls = 0

    def cancel_after_loop_guard() -> bool:
        nonlocal calls
        calls += 1
        return calls > 1

    logger = JSONLRunLogger(tmp_path)
    agent = ReActAgent(FakeProvider(), ReActConfig(run_dir=str(tmp_path)), logger=logger)

    result = await agent.run("hello", should_cancel=cancel_after_loop_guard)

    assert "interrupt" in result.answer.lower()
    # The unified execution scope probes during preflight as well as provider attempts,
    # so cancellation can now stop before the first sampling step.
    assert result.steps == 0


class _CancelDuringTurnProvider:
    """Final-answer (no-tool) provider that trips an interrupt flag while 'thinking'.

    Simulates the user pressing Esc *during* the model turn: the flag is still
    False at the loop-top guard and the provider gate (so the call dispatches and
    returns normally), and only becomes True by the time the loop re-polls after
    ``complete()`` returns. Before the post-turn re-poll existed, this Esc was
    silently swallowed and the run completed as if nothing happened.
    """

    def __init__(self) -> None:
        self.interrupted = False

    async def complete(self, messages, tools, config, stream=None, should_cancel=None) -> LLMResult:
        self.interrupted = True
        return LLMResult("Final answer: hi", stop_reason="end")


async def test_run_honors_cancel_pressed_during_final_answer_turn(tmp_path: Path) -> None:
    provider = _CancelDuringTurnProvider()
    logger = JSONLRunLogger(tmp_path)
    config = ReActConfig(run_dir=str(tmp_path), memory=MemoryConfig(enabled=False))
    agent = ReActAgent(provider, config, logger=logger)

    result = await agent.run("hello", should_cancel=lambda: provider.interrupted)

    assert "interrupt" in result.answer.lower()
    assert "Final answer" not in result.answer


async def test_run_injects_pinned_claude_md(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "CLAUDE.md").write_text("PROJECT INSTRUCTIONS HERE", encoding="utf-8")
    logger = JSONLRunLogger(tmp_path)
    config = ReActConfig(run_dir=str(tmp_path), memory=MemoryConfig(enabled=False))
    agent = ReActAgent(FakeProvider(), config, logger=logger)
    agent.session.workspace = workspace

    result = await agent.run("hello")

    # CLAUDE.md now lives in the pinned <system-reminder> userContext user message
    # (claudeMd entry), not a standalone system message.
    meta = [m for m in result.messages if m.metadata.get("pinned") == "user_context"]
    assert len(meta) == 1
    assert meta[0].role == "user"
    assert "# claudeMd\n" in meta[0].content
    assert "PROJECT INSTRUCTIONS HERE" in meta[0].content


async def test_run_skips_claude_md_when_disabled(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "CLAUDE.md").write_text("PROJECT INSTRUCTIONS HERE", encoding="utf-8")
    logger = JSONLRunLogger(tmp_path)
    config = ReActConfig(
        run_dir=str(tmp_path), memory=MemoryConfig(enabled=False), project_instructions=False
    )
    agent = ReActAgent(FakeProvider(), config, logger=logger)
    agent.session.workspace = workspace

    result = await agent.run("hello")

    # With project_instructions off there is no claudeMd entry; the userContext message
    # still carries currentDate but never the CLAUDE.md text.
    assert not any("PROJECT INSTRUCTIONS HERE" in m.content for m in result.messages)
    assert not any("# claudeMd" in m.content for m in result.messages)


async def test_react_preserves_tool_call_id_in_messages(tmp_path: Path) -> None:
    logger = JSONLRunLogger(tmp_path)
    agent = ReActAgent(ToolIdProvider(), ReActConfig(run_dir=str(tmp_path), permission="auto"), logger=logger)

    result = await agent.run("hello")

    assistant_message = next(message for message in result.messages if message.metadata.get("tool_calls"))
    tool_message = next(message for message in result.messages if message.role == "tool")
    assert assistant_message.metadata["tool_calls"][0]["id"] == "toolu_123"
    assert tool_message.metadata["tool_call_id"] == "toolu_123"


async def test_react_appends_multiple_tool_results_in_tool_call_order(tmp_path: Path) -> None:
    provider = MultiToolProvider()
    logger = JSONLRunLogger(tmp_path)
    config = ReActConfig(run_dir=str(tmp_path), permission="auto", memory=MemoryConfig(enabled=False))
    agent = ReActAgent(provider, config, logger=logger)

    result = await agent.run("hello")

    tool_messages = [message for message in result.messages if message.role == "tool"]
    assert [message.content for message in tool_messages] == ["echo: first", "echo: second"]
    assert [message.metadata["tool_call_id"] for message in tool_messages] == ["toolu_1", "toolu_2"]
    assert [message.metadata["tool_call_id"] for message in provider.second_turn_messages if message.role == "tool"] == [
        "toolu_1",
        "toolu_2",
    ]


# --- Phase 3D: bounded reactive 413 recovery ---------------------------------


class _RoundsThen413Provider:
    """Builds two tool rounds, then 413s ``fail_times`` times before succeeding.

    Calls 1 and 2 emit tool calls (so the agent accumulates two API rounds in its live
    history). The next ``fail_times`` calls raise ``LLMContextTooLongError`` — the first
    is the outer-loop 413 that triggers ``reactive_compact``; any further ones drive
    ``truncate_head_for_ptl_retry`` inside the bounded retry loop. After that it returns a
    final answer. The error text carries a parseable token gap.
    """

    def __init__(self, fail_times: int = 2) -> None:
        self.calls = 0
        self.fail_times = fail_times
        self.last_messages: list[Message] = []

    async def complete(self, messages, tools, config, stream=None, should_cancel=None) -> LLMResult:
        self.calls += 1
        self.last_messages = list(messages)
        if self.calls <= 2:
            return LLMResult(
                f"round {self.calls}",
                tool_calls=[ToolCall("echo", {"text": f"r{self.calls}"}, id=f"toolu_{self.calls}")],
                stop_reason="tool_use",
            )
        if self.calls <= 2 + self.fail_times:
            raise LLMContextTooLongError("prompt is too long: 300000 tokens > 200000")
        return LLMResult("done", stop_reason="end")


async def test_reactive_compact_retries_after_context_error(tmp_path: Path) -> None:
    logger = JSONLRunLogger(tmp_path)
    provider = FakeProvider(fail_once_context=True)
    # Disable memory so we count only the compaction retry: with memory on, the
    # post-run extraction makes a third provider call and the count is ambiguous.
    config = ReActConfig(run_dir=str(tmp_path), memory=MemoryConfig(enabled=False))
    agent = ReActAgent(provider, config, logger=logger)
    result = await agent.run("hello")
    assert result.answer
    assert provider.calls == 2


async def test_reactive_recovery_head_truncates_across_multiple_413s(tmp_path: Path) -> None:
    # Two rounds built, then 413 twice: the first 413 → reactive_compact, the second 413
    # → truncate_head_for_ptl_retry, then success. The run still completes via the bounded
    # loop, and the preserved system/userContext front survives.
    provider = _RoundsThen413Provider(fail_times=2)
    logger = JSONLRunLogger(tmp_path)
    config = ReActConfig(run_dir=str(tmp_path), permission="auto", memory=MemoryConfig(enabled=False))
    agent = ReActAgent(provider, config, logger=logger)

    result = await agent.run("kick off the work")

    assert result.answer == "done"
    # Calls: 2 rounds + 2 failed 413 retries + 1 success = 5.
    assert provider.calls == 5
    # The preserved front (base system block + pinned userContext) survived truncation.
    final = provider.last_messages
    assert final[0].role == "system"
    assert any(m.metadata.get("pinned") for m in final)


class _Always413Provider:
    """Raises ``LLMContextTooLongError`` on every call (unrecoverable overflow)."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, messages, tools, config, stream=None, should_cancel=None) -> LLMResult:
        self.calls += 1
        raise LLMContextTooLongError("prompt is too long: 300000 tokens > 200000")


async def test_reactive_recovery_propagates_when_history_cannot_shrink(tmp_path: Path) -> None:
    # The very first model call 413s with a history that has < 2 droppable rounds AND no
    # message large enough to shrink, so truncate_head returns None, shrink returns None,
    # and the error propagates — bounded, no loop.
    provider = _Always413Provider()
    logger = JSONLRunLogger(tmp_path)
    config = ReActConfig(run_dir=str(tmp_path), permission="auto", memory=MemoryConfig(enabled=False))
    agent = ReActAgent(provider, config, logger=logger)

    with pytest.raises(LLMContextTooLongError):
        await agent.run("hello")
    # Bounded: it gave up well before MAX_PTL_RETRIES could spin (no droppable rounds).
    assert provider.calls <= 2


class _GiantRoundUntilFitsProvider:
    """Seeds one giant assistant round, then 413s while any non-system message is still
    large, then returns a final answer. Exercises the single-oversized-round shrink path:
    whole-round head-truncation can't help (one big round), so the loop falls back to
    ``shrink_oversize_messages`` until the giant message is small enough to fit. The 413
    decision keys off the largest *conversation* message (not the preserved system block),
    so the test is independent of the system-prompt size.
    """

    def __init__(self, big_threshold: int = 1000) -> None:
        self.calls = 0
        self.big_threshold = big_threshold
        self.last_messages: list[Message] = []

    async def complete(self, messages, tools, config, stream=None, should_cancel=None) -> LLMResult:
        self.calls += 1
        self.last_messages = list(messages)
        if self.calls == 1:
            return LLMResult(
                "G" * 8000,
                tool_calls=[ToolCall("echo", {"text": "x"}, id="toolu_1")],
                stop_reason="tool_use",
            )
        # Only react to non-preserved conversation messages — the preserved system block
        # and the pinned userContext (which may carry a large CLAUDE.md) can't be shrunk.
        biggest = max(
            (len(m.content) for m in messages if m.role != "system" and not m.metadata.get("pinned")),
            default=0,
        )
        if biggest > self.big_threshold:
            total = sum(len(m.content) for m in messages)
            # Gap large enough to force shrinking the giant message.
            raise LLMContextTooLongError(f"prompt is too long: {total} tokens > {total - 2000}")
        return LLMResult("done", stop_reason="end")


async def test_reactive_recovery_shrinks_single_oversized_round(tmp_path: Path) -> None:
    provider = _GiantRoundUntilFitsProvider(big_threshold=1000)
    logger = JSONLRunLogger(tmp_path)
    config = ReActConfig(run_dir=str(tmp_path), permission="auto", memory=MemoryConfig(enabled=False))
    agent = ReActAgent(provider, config, logger=logger)

    result = await agent.run("kick off the work")

    # The run converges via the shrink fallback rather than spinning or propagating.
    assert result.answer == "done"
    # The giant assistant message was head/tail-truncated (carries the shrink marker).
    assert any(m.metadata.get("compressed") == "ptl_shrink" for m in provider.last_messages)


class _ManyRoundsProvider:
    """``rounds`` echo rounds, then a final answer — enough tool results for the
    per-turn hygiene stages to start clearing the stale ones (default keep-recent 5)."""

    def __init__(self, rounds: int = 7) -> None:
        self.calls = 0
        self.rounds = rounds

    async def complete(self, messages, tools, config, stream=None, should_cancel=None) -> LLMResult:
        self.calls += 1
        if self.calls <= self.rounds:
            return LLMResult(
                f"round {self.calls}",
                tool_calls=[ToolCall("echo", {"text": f"r{self.calls}"}, id=f"toolu_{self.calls}")],
                stop_reason="tool_use",
            )
        return LLMResult("done", stop_reason="end")


async def test_per_turn_hygiene_clears_stale_tool_results_without_a_fold(tmp_path: Path) -> None:
    # The default-config token gate never trips on a small conversation, but the cheap
    # hygiene stages run EVERY turn: after 7 tool rounds the first 2 results are
    # cleared in place (keep-recent 5) — no fold (no summary message), pairing intact.
    provider = _ManyRoundsProvider(7)
    logger = JSONLRunLogger(tmp_path)
    config = ReActConfig(run_dir=str(tmp_path), permission="auto", memory=MemoryConfig(enabled=False))
    agent = ReActAgent(provider, config, logger=logger)

    result = await agent.run("work through the rounds")

    assert result.answer == "done"
    tool_messages = [m for m in result.messages if m.role == "tool"]
    assert len(tool_messages) == 7
    assert [m.content for m in tool_messages[:2]] == ["[Old tool result content cleared]"] * 2
    assert [m.content for m in tool_messages[2:]] == [f"echo: r{i}" for i in range(3, 8)]
    from agent_core.compression import is_summary_message

    assert not any(is_summary_message(m) for m in result.messages)


async def test_idle_gap_shrinks_hygiene_keep_window(tmp_path: Path) -> None:
    # After an idle break longer than the configured gap (e.g. the user returns after
    # lunch), the next turn's hygiene keeps only ``microcompact_idle_keep_recent`` tool
    # results — the rest are likely stale, and the prompt cache is cold anyway
    # (reference parity: timeBasedMicrocompact).
    from agent_core.compression import CompressionConfig

    provider = _ManyRoundsProvider(3)
    logger = JSONLRunLogger(tmp_path / "runs")
    config = ReActConfig(
        run_dir=str(tmp_path / "runs"), session_dir="",
        permission="auto",
        memory=MemoryConfig(enabled=False),
        compression=CompressionConfig(microcompact_idle_gap_minutes=60, microcompact_idle_keep_recent=1),
    )
    agent = ReActAgent(provider, config, logger=logger, workspace=tmp_path)
    first = await agent.run("round one")
    # 3 results, all within the default keep window (5) — nothing cleared yet.
    assert [m.content for m in first.messages if m.role == "tool"] == [f"echo: r{i}" for i in range(1, 4)]

    # Simulate a two-hour break, then continue the same session.
    agent._last_activity_at -= 7200
    second = await agent.run("round two", history=first.messages)

    tool_messages = [m for m in second.messages if m.role == "tool"]
    assert [m.content for m in tool_messages[:2]] == ["[Old tool result content cleared]"] * 2
    assert tool_messages[2].content == "echo: r3"


class _RecordingUI(AgentUI):
    """Captures the token-usage and recap events the loop emits."""

    def __init__(self) -> None:
        self.usages: list[dict] = []
        self.recap: dict | None = None

    def on_token_usage(self, usage: dict) -> None:
        self.usages.append(usage)

    def on_run_completed(self, stats: dict) -> None:
        self.recap = stats


async def test_run_emits_token_usage_and_recap_tokens(tmp_path: Path) -> None:
    logger = JSONLRunLogger(tmp_path / "runs")
    ui = _RecordingUI()
    agent = ReActAgent(FakeProvider(), ReActConfig(run_dir=str(tmp_path / "runs"), session_dir=""),
                       logger=logger, ui=ui, workspace=tmp_path)

    await agent.run("hello")

    # FakeProvider reports usage every turn → at least one live token line was emitted,
    # carrying the running context size, the model window, and cumulative in/out.
    assert ui.usages, "expected at least one on_token_usage emission"
    last = ui.usages[-1]
    assert last["window"] > 0
    assert last["context_tokens"] >= 0
    assert last["input_tokens"] > 0
    # The gauge splits the prompt into conversation vs. the fixed run-start baseline
    # (system prompt + pinned CLAUDE.md/userContext). A short task with no history is
    # dominated by the baseline, so the conversation slice stays a small fraction of
    # the total and never exceeds it.
    assert "conversation_tokens" in last
    assert 0 <= last["conversation_tokens"] <= last["context_tokens"]
    assert last["conversation_tokens"] < last["context_tokens"], (
        "baseline (system + pinned context) should dominate a fresh short task"
    )
    # The recap carries the run's token totals (FakeProvider's fixed +8 output per turn).
    assert ui.recap is not None
    assert ui.recap["output_tokens"] > 0
    assert "input_tokens" in ui.recap and "context_tokens" in ui.recap


# --- _estimate_tokens: anchored real-usage + rough delta ---------------------


def _estimate_agent(tmp_path: Path) -> ReActAgent:
    logger = JSONLRunLogger(tmp_path)
    return ReActAgent(FakeProvider(), ReActConfig(run_dir=str(tmp_path)), logger=logger)


def test_estimate_tokens_no_anchor_is_rough_estimate_of_all(tmp_path: Path) -> None:
    agent = _estimate_agent(tmp_path)
    msgs = [Message("user", "x" * 40), Message("assistant", "y" * 8)]
    # No message carries usage → full calibrated estimate ((len//4 + overhead) per message).
    assert agent._estimate_tokens(msgs) == 12 + 2 * tokens.MESSAGE_OVERHEAD_TOKENS


def test_estimate_tokens_anchors_on_usage_plus_delta_since(tmp_path: Path) -> None:
    agent = _estimate_agent(tmp_path)
    msgs = [
        Message("user", "x" * 4000),  # before the anchor — its real cost is folded into usage
        Message("assistant", "done", metadata={"usage_tokens": 5000}),
        Message("tool", "z" * 40),  # added since the anchor → rough estimate (40//4 = 10)
        Message("user", "w" * 8),  # 8//4 = 2
    ]
    # anchor (5000) + calibrated delta (each message adds len//4 + overhead). The pre-anchor
    # 4000-char message is NOT char-counted — its footprint is inside the 5000 anchor.
    assert agent._estimate_tokens(msgs) == 5012 + 2 * tokens.MESSAGE_OVERHEAD_TOKENS


def test_estimate_tokens_uses_the_most_recent_anchor(tmp_path: Path) -> None:
    agent = _estimate_agent(tmp_path)
    msgs = [
        Message("assistant", "a", metadata={"usage_tokens": 1000}),
        Message("tool", "x" * 40),
        Message("assistant", "b", metadata={"usage_tokens": 7000}),  # most recent anchor
        Message("tool", "y" * 8),  # 8//4 = 2
    ]
    assert agent._estimate_tokens(msgs) == 7002 + tokens.MESSAGE_OVERHEAD_TOKENS


def test_estimate_tokens_falls_back_when_anchor_folded_away(tmp_path: Path) -> None:
    agent = _estimate_agent(tmp_path)
    # After a compaction fold the anchor-bearing assistant turns are gone; the summary is
    # a plain USER message with no usage_tokens → fall back to a full rough estimate.
    msgs = [
        Message("user", "summary " + "s" * 33, metadata={"post_compact": True}),
        Message("user", "y" * 8),
    ]
    assert agent._estimate_tokens(msgs) == 21  # ceil(41/4)+overhead + ceil(8/4)+overhead


class _BlockingPostSamplingHook:
    """A PostSampling observer that parks until cancelled (stands in for a slow hook)."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def after_sampling(self, ctx: HookContext) -> None:
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


class _BlockingLabelSummarizer:
    """A tool-use label summarizer that parks until cancelled."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def __call__(self, batch, last_assistant_text: str, *, scope=None) -> str | None:
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


class _ExplodingMidTurnProvider:
    """Turn 1 requests the echo tool; turn 2 fails once the background tasks started."""

    def __init__(self, background_started: list[asyncio.Event]) -> None:
        self.calls = 0
        self._background_started = background_started

    async def complete(self, messages, tools, config, stream=None, should_cancel=None) -> LLMResult:
        self.calls += 1
        if self.calls == 1:
            return LLMResult(
                "calling echo",
                tool_calls=[ToolCall("echo", {"text": "hi"}, id="toolu_1")],
                stop_reason="tool_use",
            )
        for started in self._background_started:
            await asyncio.wait_for(started.wait(), timeout=2)
        raise RuntimeError("provider exploded mid-turn")


class _LiveUIStub(AgentUI):
    is_live = True


async def test_provider_error_reaps_run_scoped_tasks_and_session_end_fires_once(tmp_path: Path) -> None:
    post_sampling = _BlockingPostSamplingHook()
    summarizer = _BlockingLabelSummarizer()
    session_end_scopes: list[object] = []

    class SessionEndSpy:
        async def on_session_end(self, ctx: HookContext) -> None:
            session_end_scopes.append(ctx.execution_scope)

    agent = ReActAgent(
        _ExplodingMidTurnProvider([post_sampling.started, summarizer.started]),
        ReActConfig(
            run_dir=str(tmp_path),
            session_dir="",
            permission="auto",
            memory=MemoryConfig(enabled=False),
            project_instructions=False,
            git_context=False,
        ),
        hooks=HookPipeline(
            post_sampling_hooks=[post_sampling],
            session_end_hooks=[SessionEndSpy()],
        ),
        ui=_LiveUIStub(),
    )
    agent._tool_use_summarizer = summarizer

    before = asyncio.all_tasks()
    with pytest.raises(RuntimeError, match="provider exploded mid-turn"):
        await agent.run("explode on the second turn")

    # The exception escape ran the _run_scoped finally: both fire-and-forget tasks
    # were cancelled and reaped instead of leaking past the crashed run.
    assert post_sampling.cancelled.is_set()
    assert summarizer.cancelled.is_set()
    leaked = [task for task in asyncio.all_tasks() - before if not task.done()]
    assert leaked == []

    # Host-driven session end still fires exactly once after the crashed run, with a
    # standalone execution scope on the hook context even though no run is active.
    await agent.fire_session_end("test_exit")
    await agent.fire_session_end("test_exit")
    assert len(session_end_scopes) == 1
    assert session_end_scopes[0] is not None
