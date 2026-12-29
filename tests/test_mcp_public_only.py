"""public-only MCP hardening: SSE gets the pinned client; WS stays rejected."""

from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import replace

import pytest

from agent_core.mcp.client import MCPClientManager
from agent_core.mcp.config import MCPConfig, MCPServerConfig


def _server(**overrides) -> MCPServerConfig:
    base = dict(name="remote", transport="streamable-http", url="https://example.com/mcp")
    base.update(overrides)
    return replace(MCPServerConfig(), **base)


async def test_public_only_rejects_websocket_transport() -> None:
    manager = MCPClientManager(MCPConfig())
    server = _server(transport="ws", network_policy="public-only")
    with pytest.raises(ValueError, match="streamable HTTPS or SSE"):
        async with AsyncExitStack() as stack:
            await manager._open_transport(stack, server)


async def test_public_only_rejects_plain_http_and_credentials() -> None:
    manager = MCPClientManager(MCPConfig())
    with pytest.raises(ValueError):
        async with AsyncExitStack() as stack:
            await manager._open_transport(
                stack, _server(transport="sse", url="http://example.com/mcp", network_policy="public-only")
            )
    with pytest.raises(ValueError, match="credentials"):
        async with AsyncExitStack() as stack:
            await manager._open_transport(
                stack,
                _server(transport="sse", network_policy="public-only", headers={"Authorization": "x"}),
            )


async def test_public_only_rejects_private_resolution() -> None:
    manager = MCPClientManager(MCPConfig())
    with pytest.raises(ValueError, match="non-public address"):
        async with AsyncExitStack() as stack:
            await manager._open_transport(
                stack, _server(transport="sse", url="https://localhost/mcp", network_policy="public-only")
            )


async def test_public_only_sse_uses_pinned_client(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _FakeStreams:
        async def __aenter__(self):
            return ("read", "write")

        async def __aexit__(self, *exc):
            return False

    def fake_sse_client(url, **kwargs):
        captured.update(kwargs)
        return _FakeStreams()

    monkeypatch.setattr("agent_core.mcp.client._validate_public_remote", lambda url: ("93.184.216.34",))
    monkeypatch.setattr("mcp.client.sse.sse_client", fake_sse_client)

    manager = MCPClientManager(MCPConfig())
    server = _server(transport="sse", network_policy="public-only")
    async with AsyncExitStack() as stack:
        read, write = await manager._open_transport(stack, server)
    assert (read, write) == ("read", "write")
    # The pinned, proxy-free, redirect-free client was supplied as the factory.
    factory = captured.get("httpx_client_factory")
    assert factory is not None
    client = factory()
    assert getattr(client, "follow_redirects", None) is False


async def test_public_only_sse_is_accepted_now() -> None:
    # The guard list itself: sse is inside, ws is outside.
    manager = MCPClientManager(MCPConfig())
    monkey_url = "https://example.com/mcp"
    try:
        async with AsyncExitStack() as stack:
            await manager._open_transport(
                stack, _server(transport="sse", url=monkey_url, network_policy="public-only")
            )
    except ValueError as exc:
        # Allowed transports fail *connecting*, never on the policy check.
        assert "requires streamable HTTPS or SSE" not in str(exc)
    except Exception:
        pass
