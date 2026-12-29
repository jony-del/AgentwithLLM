from agent_core.models import Message
from agent_core.providers.base import ProviderConfig
from agent_core.providers.claude import ClaudeProvider
from agent_core.providers.openai_compat import OpenAICompatProvider
from agent_core.providers.openai_responses import OpenAIResponsesProvider


def test_retry_delay_fraction_and_non_finite_values():
    for provider in (ClaudeProvider, OpenAICompatProvider, OpenAIResponsesProvider):
        assert provider._parse_retry_after("0.25") == 0.25
        for bad in ["nan", "inf", "-1", "1e999"]:
            assert provider._parse_retry_after(bad) is None


def test_cache_boundaries_do_not_change_tool_definitions():
    tools = [{"name": "x", "input_schema": {"type": "object"}}]
    provider = ClaudeProvider(api_key="test")
    messages = [Message("system", "fixed"), Message("user", "query")]
    body = provider._build_body(messages, tools, ProviderConfig(prompt_cache=True))
    assert body["system"][0]["cache_control"]["type"] == "ephemeral"
    assert "cache_control" in body["tools"][0]
    assert "cache_control" not in tools[0]
    assert provider._build_body(messages, tools, ProviderConfig())["system"] == "fixed"


def test_semantic_batch_deduplicates_without_reordering():
    from agent_core.memory.semantic import SemanticDeduper

    class Backend:
        def embed(self, texts):
            assert texts == ["a", "b"]
            return [[1], [2]]

    assert SemanticDeduper(Backend(), threshold=1, confirm=1).embed_all(["a", "b", "a"]) == [[1], [2], [1]]


def test_cached_toml_isolated_from_mutation_and_same_size_edit(tmp_path):
    from agent_core.config import _read_toml

    path = tmp_path / "settings.toml"
    path.write_text("[a]\nn=1")
    _read_toml(path)["a"]["n"] = 3
    assert _read_toml(path)["a"]["n"] == 1
    path.write_text("[a]\nn=2")
    assert _read_toml(path)["a"]["n"] == 2


async def test_summary_map_concurrency_bounded():
    import asyncio
    from agent_core.compression import CompressionConfig, CompressionPipeline

    pipeline = CompressionPipeline(CompressionConfig(
        summary_input_max_chars=1000, summary_total_input_max_chars=4000,
        summary_max_chunks=4, summary_map_output_tokens=100,
        summary_total_output_tokens=1000, compact_summary_start_tokens=400,
        summary_map_concurrency=2,
    ))
    peak = active = 0

    async def summarize(messages):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1
        return "summary"

    _, note, meta = await pipeline._collapse_prefix(
        [Message("user", str(i) + "x" * 900) for i in range(100)], summarize)
    assert note == "llm_summary"
    assert peak == 2 and active == 0
    assert meta["output_budget_tokens"] <= 1000


async def test_inbox_signal_after_durable_send_and_release(tmp_path):
    from agent_core.agents.team import TeamStore

    store = TeamStore(tmp_path)
    team = (await store.create_team("alpha", "ship"))["id"]
    await store.add_member(team, "worker", "developer")
    event = store.inbox_event(team, "worker")
    await store.send_message(team, "leader", "worker", "hello")
    assert event.is_set() and await store.read_inbox(team, "worker")
    event.clear()
    await store.set_member_state(team, "worker", released=True)
    assert event.is_set() and await store.is_released(team, "worker")
    store.forget_inbox(team, "worker")


def test_journal_failure_blocks_later_ack(tmp_path, monkeypatch):
    import pytest
    from agent_core.tools import transaction as tx

    journal = tx.TurnExecutionJournal(tx.JournalStorage.local(tmp_path / "state", workspace=tmp_path))
    try:
        def fail(fd):
            raise OSError("disk full")
        with monkeypatch.context() as patch:
            patch.setattr(tx.os, "fsync", fail)
            journal.record_telemetry(tx.RecoveryState.DISCOVERED)
            with pytest.raises(tx.JournalWriteError):
                journal.record(tx.RecoveryState.ADMITTED)
        with pytest.raises(tx.JournalWriteError):
            journal.record(tx.RecoveryState.AUTHORIZED)
    finally:
        journal.close()


def test_journal_groups_queued_records_before_durable_ack(tmp_path, monkeypatch):
    import json
    import threading
    from agent_core.tools import transaction as tx

    journal = tx.TurnExecutionJournal(tx.JournalStorage.local(tmp_path / "state", workspace=tmp_path))
    first = threading.Event()
    resume = threading.Event()
    sync = tx.os.fsync
    syncs = []

    def count_sync(fd):
        syncs.append(fd)
        if len(syncs) == 1:
            first.set()
            assert resume.wait(5)
        sync(fd)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(tx.os, "fsync", count_sync)
            journal.record_telemetry(tx.RecoveryState.DISCOVERED)
            assert first.wait(5)
            for ordinal in range(12):
                journal.record_telemetry(tx.RecoveryState.DISCOVERED, ordinal=ordinal)
            resume.set()
            journal.record(tx.RecoveryState.ADMITTED)
            assert 2 <= len(syncs) <= 3
            records = [json.loads(line) for line in journal.path.read_text("utf8").splitlines()]
            assert len(records) == 14
            assert all(b["previous_checksum"] == a["checksum"] for a, b in zip(records, records[1:]))
    finally:
        resume.set()
        journal.close()


def test_provider_stream_fragments_preserve_signature_and_initial_text():
    class Sink:
        def on_thinking_delta(self, text):
            pass

    block = ClaudeProvider._start_block({"type": "thinking", "thinking": "a", "signature": "x"})
    for chunk in ("b", "c"):
        ClaudeProvider._apply_delta(block, {"type": "thinking_delta", "thinking": chunk}, Sink())
        ClaudeProvider._apply_delta(block, {"type": "signature_delta", "signature": chunk}, Sink())
    replay = []
    ClaudeProvider._finalize_block(block, [], [], replay, [])
    assert replay == [{"type": "thinking", "thinking": "abc", "signature": "xbc"}]
