"""Structured tracing: null default, recording tracer, agent span emission."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from agent_core import tracing
from agent_core.providers.fake import FakeProvider
from agent_core.react import ReActAgent, ReActConfig


class _Recorder:
    def __init__(self) -> None:
        self.spans: list[tuple[str, dict]] = []

    @contextmanager
    def span(self, name, **attrs):
        self.spans.append((name, dict(attrs)))
        yield tracing._NullSpan()


def test_null_tracer_is_free_and_harmless() -> None:
    tracing.configure(None)
    with tracing.span("noop", a=1) as handle:
        handle.set_attribute("k", "v")
    assert tracing.current() is not None


def test_recording_tracer_captures_spans() -> None:
    recorder = _Recorder()
    tracing.configure(recorder)
    try:
        with tracing.span("outer", k=1):
            with tracing.span("inner", v=2):
                pass
    finally:
        tracing.configure(None)
    assert [name for name, _ in recorder.spans] == ["outer", "inner"]
    assert recorder.spans[0][1] == {"k": 1}


async def test_agent_run_emits_llm_and_tool_spans(tmp_path: Path) -> None:
    from agent_core.models import LLMResult, ToolCall

    recorder = _Recorder()
    tracing.configure(recorder)
    try:
        class Provider(FakeProvider):
            def __init__(self) -> None:
                super().__init__()
                self._calls = 0

            async def complete(self, messages, tools, config, stream=None, **kwargs):
                self._calls += 1
                if self._calls == 1:
                    return LLMResult(
                        "write",
                        tool_calls=[ToolCall("write_text_file", {"path": "a.txt", "content": "x"}, id="w1")],
                        stop_reason="tool_use",
                    )
                return await super().complete(messages, tools, config, stream, **kwargs)

        (tmp_path / "ws").mkdir(exist_ok=True)
        agent = ReActAgent(
            Provider(),
            ReActConfig(run_dir=str(tmp_path), permission="bypass"),
            workspace=tmp_path / "ws",
        )
        await agent.run("write a file")
    finally:
        tracing.configure(None)
    names = [name for name, _ in recorder.spans]
    assert "llm.complete" in names
    assert "tool.execute" in names


def test_configure_from_env_is_noop_without_flag(monkeypatch) -> None:
    monkeypatch.delenv("AGENT_TRACING", raising=False)
    assert tracing.configure_from_env() is False
    # An unsupported mode also stays off (even if otel were importable).
    monkeypatch.setenv("AGENT_TRACING", "bogus")
    assert tracing.configure_from_env() is False


class _AttributeSpan:
    def __init__(self) -> None:
        self.attributes: dict = {}

    def set_attribute(self, key, value) -> None:
        self.attributes[key] = value

    def record_exception(self, exc) -> None:
        pass


class _AttributeRecorder(_Recorder):
    """Capture post-hoc attributes, not just the span-open attributes."""

    def __init__(self) -> None:
        super().__init__()
        self.open_spans: list[_AttributeSpan] = []

    @contextmanager
    def span(self, name, **attrs):
        self.spans.append((name, dict(attrs)))
        handle = _AttributeSpan()
        handle.attributes.update(attrs)
        self.open_spans.append(handle)
        yield handle


async def test_permission_evaluation_emits_span_with_decision(tmp_path: Path) -> None:
    from agent_core.models import LLMResult, ToolCall

    recorder = _AttributeRecorder()
    tracing.configure(recorder)
    try:

        class Provider(FakeProvider):
            def __init__(self) -> None:
                super().__init__()
                self._calls = 0

            async def complete(self, messages, tools, config, stream=None, **kwargs):
                self._calls += 1
                if self._calls == 1:
                    return LLMResult(
                        "write",
                        tool_calls=[ToolCall("write_text_file", {"path": "a.txt", "content": "x"}, id="w1")],
                        stop_reason="tool_use",
                    )
                return await super().complete(messages, tools, config, stream, **kwargs)

        (tmp_path / "ws").mkdir(exist_ok=True)
        agent = ReActAgent(
            Provider(),
            ReActConfig(run_dir=str(tmp_path), permission="bypass"),
            workspace=tmp_path / "ws",
        )
        await agent.run("write a file")
    finally:
        tracing.configure(None)
    permission_spans = [attrs for name, attrs in recorder.spans if name == "permission.evaluate"]
    assert permission_spans, "expected a permission.evaluate span"
    assert all(attrs["tool"] == "write_text_file" for attrs in permission_spans)
    opened = [attrs for attrs in (span.attributes for span in recorder.open_spans)
              if attrs.get("tool") == "write_text_file" and "decision" in attrs]
    assert opened and opened[0]["decision"] == "allow"
    assert opened[0]["source"]
