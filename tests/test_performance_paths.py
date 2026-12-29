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
