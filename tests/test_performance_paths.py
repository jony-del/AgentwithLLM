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
