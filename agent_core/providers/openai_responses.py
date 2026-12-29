"""OpenAI Responses API provider.

Speaks OpenAI's ``/v1/responses`` protocol directly over httpx. This is distinct
from :class:`OpenAICompatProvider`, which intentionally remains on the older
``/v1/chat/completions`` shape for compatible endpoints.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
from collections.abc import Callable
from typing import Any

import httpx

from agent_core import credentials
from agent_core.models import (
    LLMContextTooLongError,
    LLMResult,
    LLMTransientError,
    Message,
    TokenUsage,
    ToolCall,
)
from agent_core.providers.base import (
    LLMProvider,
    ProviderCapabilities,
    ProviderConfig,
    StreamedToolCall,
    StreamHandler,
    notify_streamed_tool_call,
    provider_attempt,
)
from agent_core.providers.openai_capabilities import (
    capabilities_for_responses_model,
    reasoning_effort_for_model,
)
from agent_core.providers.openai_errors import format_openai_error, parse_openai_error
from agent_core.providers.errors import is_context_overflow
from agent_core.execution import ExecutionScope

_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
_MAX_RETRY_AFTER = 30.0
_REPLAY_OUTPUT_TYPES = {"message", "function_call", "reasoning", "output_text"}


def _default_retry_notice(message: str) -> None:
    print(message, file=sys.stderr)


def _json_clone(value: Any) -> Any:
    """Return a plain JSON-compatible clone, stringifying impossible leaves."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


class _ResponsesStreamAccumulator:
    def __init__(self) -> None:
        self.completed_response: dict[str, Any] | None = None
        self.text_parts: list[str] = []
        self.thinking_parts: list[str] = []
        self.output_items: dict[str, dict[str, Any]] = {}
        self.output_order: list[str] = []
        self.identity_aliases: dict[str, str] = {}
        self.provider_item_ids: dict[str, str] = {}
        self.function_args: dict[str, list[str]] = {}
        self.completed_function_args: set[str] = set()
        self.emitted_function_calls: set[str] = set()
        self.function_ordinals: dict[str, int] = {}
        self.completed_count = 0
        self.protocol_invalid = False
        self.stop_reason: str | None = None
        self.usage: TokenUsage | None = None

    def result(self) -> LLMResult:
        if self.completed_response is not None:
            parsed = OpenAIResponsesProvider._parse_response(self.completed_response)
            if not parsed.thinking and self.thinking_parts:
                parsed.thinking = "".join(self.thinking_parts)
            parsed.termination_proven = (
                self.completed_count == 1
                and not self.protocol_invalid
                and self.completed_response.get("status") == "completed"
            )
            parsed.termination_event = (
                "response.completed" if parsed.termination_proven else None
            )
            return parsed
        output = [self.output_items[key] for key in self.output_order if key in self.output_items]
        text = "".join(self.text_parts)
        calls = OpenAIResponsesProvider._parse_function_calls(output)
        thinking_parts = OpenAIResponsesProvider._parse_reasoning_display_parts(output) or self.thinking_parts
        return LLMResult(
            content=text,
            tool_calls=calls,
            stop_reason=self.stop_reason,
            raw={},
            thinking="".join(thinking_parts),
            usage=self.usage,
            provider_state={"output": _json_clone(output)} if output else {},
            termination_proven=False,
        )


class OpenAIResponsesProvider(LLMProvider):
    """OpenAI Responses API over httpx: state replay, streaming, retries, tools."""

    capabilities = ProviderCapabilities("explicit")

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        max_retries: int = 2,
        initial_backoff: float = 0.5,
        max_backoff: float = 8.0,
        backoff_multiplier: float = 2.0,
        on_retry: Callable[[str], None] | None = _default_retry_notice,
    ) -> None:
        self.api_key = api_key or credentials.get_api_key("OPENAI_API_KEY")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com").rstrip("/")
        self.max_retries = max(0, max_retries)
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff
        self.backoff_multiplier = backoff_multiplier
        self._on_retry = on_retry
        self._rng = random.Random()
        self._client: Any = None
        self._client_loop: Any = None
        self._transport: Any = None

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        config: ProviderConfig,
        stream: StreamHandler | None = None,
        should_cancel: Callable[[], bool] | None = None,
        scope: ExecutionScope | None = None,
    ) -> LLMResult:
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is required for the OpenAI Responses provider "
                "(set the env var, or run `polaris setup` to store it in the OS credential store)"
            )
        if not config.model:
            raise RuntimeError("OpenAIResponsesProvider needs an explicit model (--model / config.model)")

        streaming = stream is not None and config.stream
        client = await self._get_client()
        body = self._build_body(messages, tools, config, streaming=streaming)
        url = f"{self.base_url}/v1/responses"

        if not streaming:

            async def send_once() -> dict[str, Any]:
                response = await client.post(url, json=body, headers=self._headers(), timeout=config.timeout)
                if response.status_code >= 400:
                    raise httpx.HTTPStatusError("error", request=response.request, response=response)
                return response.json()

            payload = await self._request_with_retry(send_once, model=config.model, scope=scope)
            return self._parse_response(payload)

        async def open_stream():
            request = client.build_request("POST", url, json=body, headers=self._headers(), timeout=config.timeout)
            response = await client.send(request, stream=True)
            if response.status_code >= 400:
                await response.aread()
                await response.aclose()
                raise httpx.HTTPStatusError("error", request=request, response=response)
            return response

        response = await self._request_with_retry(open_stream, model=config.model, scope=scope)
        try:
            consumed = self._consume_stream(response, stream, should_cancel)
            return await scope.run_awaitable(consumed) if scope is not None else await consumed
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            raise LLMTransientError(
                f"OpenAI Responses stream interrupted: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            await response.aclose()

    # --- request shape ---------------------------------------------------------

    def _build_body(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        config: ProviderConfig,
        streaming: bool = False,
    ) -> dict[str, Any]:
        capabilities = capabilities_for_responses_model(config.model)
        preserve_reasoning = capabilities.supports_reasoning
        body: dict[str, Any] = {
            "model": config.model,
            "input": self._format_input(messages, preserve_reasoning=preserve_reasoning),
            "max_output_tokens": config.max_tokens,
            "store": False,
        }
        if capabilities.include_encrypted_reasoning:
            body["include"] = ["reasoning.encrypted_content"]
        effort = reasoning_effort_for_model(config.model, config.effort)
        if effort is not None:
            body["reasoning"] = {"effort": effort}
        if streaming:
            body["stream"] = True
        if tools:
            body["tools"] = [self._format_tool(schema) for schema in tools]
        if config.prompt_cache:
            import hashlib

            prefix = json.dumps([config.model, body.get("tools", [])], sort_keys=True)
            body["prompt_cache_key"] = hashlib.sha256(prefix.encode()).hexdigest()
        return body

    @staticmethod
    def _format_tool(schema: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "function",
            "name": schema.get("name", ""),
            "description": schema.get("description", ""),
            "parameters": schema.get("input_schema", {"type": "object"}),
        }

    def _format_input(self, messages: list[Message], *, preserve_reasoning: bool) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "system":
                items.append({"role": "system", "content": message.content})
            elif message.role == "user":
                items.append({"role": "user", "content": message.content})
            elif message.role == "tool":
                items.append(self._format_function_call_output(message))
            elif message.role == "assistant":
                items.extend(self._format_assistant_items(message, preserve_reasoning=preserve_reasoning))
        return items

    def _format_assistant_items(self, message: Message, *, preserve_reasoning: bool) -> list[dict[str, Any]]:
        state = message.metadata.get("provider_state")
        if message.metadata.get("compressed") is None and isinstance(state, dict):
            output = state.get("output")
            if isinstance(output, list):
                replay = [
                    item
                    for item in output
                    if isinstance(item, dict) and (preserve_reasoning or item.get("type") != "reasoning")
                ]
                if replay:
                    return _json_clone(replay)

        items: list[dict[str, Any]] = []
        if message.content:
            items.append(self._message_item("assistant", message.content, output=True))
        tool_calls = message.metadata.get("tool_calls", [])
        if isinstance(tool_calls, list):
            for index, tool_call in enumerate(tool_calls):
                if not isinstance(tool_call, dict):
                    continue
                name = tool_call.get("name")
                if not isinstance(name, str) or not name:
                    continue
                arguments = tool_call.get("arguments") or {}
                if not isinstance(arguments, dict):
                    arguments = {}
                call_id = str(tool_call.get("id") or f"call_{index}")
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    }
                )
        return items

    @staticmethod
    def _message_item(role: str, content: str, *, output: bool = False) -> dict[str, Any]:
        block_type = "output_text" if output else "input_text"
        return {"type": "message", "role": role, "content": [{"type": block_type, "text": content}]}

    @staticmethod
    def _format_function_call_output(message: Message) -> dict[str, Any]:
        tool_call_id = message.metadata.get("tool_call_id")
        return {
            "type": "function_call_output",
            "call_id": str(tool_call_id) if tool_call_id else (message.name or "call_0"),
            "output": message.content,
        }

    def _headers(self) -> dict[str, str]:
        return {"content-type": "application/json", "authorization": f"Bearer {self.api_key}"}

    # --- response parsing ------------------------------------------------------

    @staticmethod
    def _parse_response(payload: dict[str, Any]) -> LLMResult:
        raw_output = payload.get("output")
        output: list[Any] = raw_output if isinstance(raw_output, list) else []
        text_parts = OpenAIResponsesProvider._parse_text_parts(output)
        tool_calls = OpenAIResponsesProvider._parse_function_calls(output)
        return LLMResult(
            content="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=OpenAIResponsesProvider._stop_reason(payload, tool_calls),
            raw=payload,
            thinking="".join(OpenAIResponsesProvider._parse_reasoning_display_parts(output)),
            usage=OpenAIResponsesProvider._parse_usage(payload.get("usage")),
            provider_state={"output": _json_clone(output)} if output else {},
            termination_proven=payload.get("status") == "completed",
            termination_event=(
                "http_response" if payload.get("status") == "completed" else None
            ),
        )

    @staticmethod
    def _parse_text_parts(output: list[Any]) -> list[str]:
        parts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "message":
                content = item.get("content")
                if isinstance(content, str):
                    parts.append(content)
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") in {"output_text", "text"}:
                            parts.append(str(block.get("text") or ""))
            elif item_type in {"output_text", "text"}:
                parts.append(str(item.get("text") or ""))
        return parts

    @classmethod
    def _parse_reasoning_display_parts(cls, output: list[Any]) -> list[str]:
        parts: list[str] = []
        for item in output:
            parts.extend(cls._extract_reasoning_display_parts(item))
        return parts

    @classmethod
    def _extract_reasoning_display_parts(cls, value: Any) -> list[str]:
        """Return human-readable reasoning summary text, never encrypted state."""
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            nested_parts: list[str] = []
            for item in value:
                nested_parts.extend(cls._extract_reasoning_display_parts(item))
            return nested_parts
        if not isinstance(value, dict):
            return []

        kind = str(value.get("type") or "").lower()
        is_reasoning = "reasoning" in kind or kind in {"summary_text", "summary"}
        reasoning_parts: list[str] = []
        if is_reasoning:
            if "encrypted" in kind:
                return []
            for key in ("summary", "content"):
                reasoning_parts.extend(cls._extract_reasoning_display_parts(value.get(key)))
            for key in ("text", "delta"):
                text = value.get(key)
                if isinstance(text, str) and text:
                    reasoning_parts.append(text)
        else:
            # Some streaming events carry a top-level summary even when their event
            # type, not the nested block, names the reasoning summary shape.
            for key in ("summary", "reasoning", "reasoning_summary"):
                if key in value:
                    reasoning_parts.extend(cls._extract_reasoning_display_parts(value.get(key)))
        return reasoning_parts

    @staticmethod
    def _parse_function_calls(output: list[Any]) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for index, item in enumerate(output):
            if not isinstance(item, dict) or item.get("type") != "function_call":
                continue
            name = item.get("name")
            if not isinstance(name, str) or not name:
                continue
            call_id = str(item.get("call_id") or item.get("id") or f"call_{index}")
            arguments = OpenAIResponsesProvider._parse_arguments(item.get("arguments") or "{}")
            calls.append(ToolCall(name=name, arguments=arguments, id=call_id))
        return calls

    @staticmethod
    def _parse_arguments(arguments_raw: Any) -> dict[str, Any]:
        try:
            arguments = json.loads(arguments_raw) if isinstance(arguments_raw, str) else dict(arguments_raw)
        except (TypeError, ValueError):
            return {"_raw_arguments": str(arguments_raw)}
        if not isinstance(arguments, dict):
            return {"_raw_arguments": str(arguments_raw)}
        return arguments

    @staticmethod
    def _parse_usage(usage_raw: Any) -> TokenUsage | None:
        if not isinstance(usage_raw, dict):
            return None
        input_total = int(usage_raw.get("input_tokens") or 0)
        details = usage_raw.get("input_tokens_details")
        cached = 0
        if isinstance(details, dict):
            cached = int(details.get("cached_tokens") or 0)
        # ``input_tokens`` includes the cached prefix; split it so context_tokens
        # (non-cached input + cache read) stays exact and cache hits are visible.
        cached = min(max(0, cached), max(0, input_total))
        return TokenUsage(
            input_tokens=max(0, input_total - cached),
            output_tokens=int(usage_raw.get("output_tokens") or 0),
            cache_read_input_tokens=cached,
        )

    @staticmethod
    def _stop_reason(payload: dict[str, Any], tool_calls: list[ToolCall]) -> str | None:
        details = payload.get("incomplete_details")
        reason = details.get("reason") if isinstance(details, dict) else None
        if reason == "max_output_tokens":
            return "max_tokens"
        if tool_calls:
            return "tool_calls"
        status = payload.get("status")
        if status == "incomplete" and reason:
            return str(reason)
        return str(status) if status is not None else None

    # --- streaming -------------------------------------------------------------

    async def _consume_stream(
        self,
        response: Any,
        sink: StreamHandler | None,
        should_cancel: Callable[[], bool] | None,
    ) -> LLMResult:
        acc = _ResponsesStreamAccumulator()
        async for event in self._iter_sse_events(response.aiter_lines()):
            if should_cancel is not None and should_cancel():
                raise asyncio.CancelledError("OpenAI Responses stream cancelled by user")
            self._handle_sse_event(event, acc, sink)
        return acc.result()

    @staticmethod
    def _identity_candidates(
        event: dict[str, Any], item: dict[str, Any] | None = None
    ) -> list[str]:
        """Return typed aliases so item ids and numeric indexes cannot collide."""

        candidates: list[str] = []
        item_id = event.get("item_id")
        if item_id is not None:
            candidates.append(f"item:{item_id}")
        if item is not None and item.get("id") is not None:
            candidates.append(f"item:{item['id']}")
        output_index = event.get("output_index")
        if output_index is not None:
            candidates.append(f"output:{output_index}")
        legacy_index = event.get("index")
        if legacy_index is not None:
            candidates.append(f"output:{legacy_index}")
        if item is not None and item.get("call_id") is not None:
            candidates.append(f"call:{item['call_id']}")
        return candidates or ["output:0"]

    @classmethod
    def _item_key(
        cls,
        event: dict[str, Any],
        acc: _ResponsesStreamAccumulator,
        item: dict[str, Any] | None = None,
    ) -> str:
        candidates = cls._identity_candidates(event, item)
        existing = {
            acc.identity_aliases[candidate]
            for candidate in candidates
            if candidate in acc.identity_aliases
        }
        if len(existing) > 1:
            acc.protocol_invalid = True
        canonical = next(iter(existing), candidates[0])
        for candidate in candidates:
            previous = acc.identity_aliases.get(candidate)
            if previous is not None and previous != canonical:
                acc.protocol_invalid = True
            acc.identity_aliases[candidate] = canonical
        if item is not None and item.get("id") is not None:
            acc.provider_item_ids[canonical] = str(item["id"])
        elif event.get("item_id") is not None:
            acc.provider_item_ids[canonical] = str(event["item_id"])
        return canonical

    def _handle_sse_event(
        self,
        event: dict[str, Any],
        acc: _ResponsesStreamAccumulator,
        sink: StreamHandler | None,
    ) -> None:
        etype = event.get("type")
        if etype == "response.created":
            return
        if etype == "response.output_text.delta":
            chunk = str(event.get("delta") or "")
            acc.text_parts.append(chunk)
            if sink is not None and chunk:
                sink.on_text_delta(chunk)
            return
        if etype in {"response.output_item.added", "response.output_item.done"}:
            item = event.get("item")
            if isinstance(item, dict):
                key = self._item_key(event, acc, item)
                clean = _json_clone(item)
                if clean.get("type") == "function_call" and key not in acc.function_ordinals:
                    acc.function_ordinals[key] = len(acc.function_ordinals)
                if clean.get("type") in _REPLAY_OUTPUT_TYPES:
                    if key not in acc.output_items:
                        acc.output_order.append(key)
                    acc.output_items[key] = clean
                display_parts = self._extract_reasoning_display_parts(clean) if etype == "response.output_item.done" else []
                if display_parts:
                    text = "".join(display_parts)
                    acc.thinking_parts.append(text)
                    if sink is not None:
                        sink.on_thinking_delta(text)
                if clean.get("type") == "function_call" and key in acc.function_args:
                    clean["arguments"] = "".join(acc.function_args[key]) or clean.get("arguments", "")
                    acc.output_items[key] = clean
                if etype == "response.output_item.done":
                    self._maybe_emit_function_call(key, acc, sink, item_done=True)
            return
        if etype in {"response.function_call_arguments.delta", "response.function_call_arguments.done"}:
            key = self._item_key(event, acc)
            slot = acc.function_args.setdefault(key, [])
            delta = event.get("delta")
            if delta:
                slot.append(str(delta))
                if sink is not None:
                    item = acc.output_items.get(key, {})
                    sink.on_tool_args_delta(str(item.get("name") or "?"), str(delta))
            arguments = event.get("arguments")
            if isinstance(arguments, str):
                acc.function_args[key] = [arguments]
            item = acc.output_items.get(key)
            if item is not None:
                item["arguments"] = "".join(acc.function_args.get(key, [])) or item.get("arguments", "")
            if etype == "response.function_call_arguments.done":
                acc.completed_function_args.add(key)
                self._maybe_emit_function_call(key, acc, sink, item_done=False)
            return
        if etype in {"response.reasoning_summary_text.delta", "response.reasoning_text.delta", "response.reasoning.delta"}:
            chunk = str(event.get("delta") or event.get("text") or "")
            if chunk:
                acc.thinking_parts.append(chunk)
                if sink is not None:
                    sink.on_thinking_delta(chunk)
            return
        if etype == "response.completed":
            acc.completed_count += 1
            response_payload = event.get("response")
            if isinstance(response_payload, dict):
                if acc.completed_response is None:
                    acc.completed_response = response_payload
                else:
                    acc.protocol_invalid = True
            else:
                acc.protocol_invalid = True
            return
        if etype in {"response.failed", "response.incomplete", "error"}:
            error = event.get("error") or event.get("response") or event
            raise LLMTransientError(f"OpenAI Responses stream error: {error}")

    @staticmethod
    def _maybe_emit_function_call(
        key: str,
        acc: _ResponsesStreamAccumulator,
        sink: StreamHandler | None,
        *,
        item_done: bool,
    ) -> None:
        """Emit once an output item or its explicit argument stream is complete."""
        if key in acc.emitted_function_calls:
            return
        item = acc.output_items.get(key)
        if not isinstance(item, dict) or item.get("type") != "function_call":
            return
        # ``output_item.done`` is authoritative for the item. Some Responses-compatible
        # servers instead send only ``function_call_arguments.done``; accept that once
        # the corresponding item has already been observed.
        if not item_done and key not in acc.completed_function_args:
            return
        calls = OpenAIResponsesProvider._parse_function_calls([item])
        if not calls:
            return
        acc.emitted_function_calls.add(key)
        ordinal = acc.function_ordinals.get(key)
        call_id = str(calls[0].id or "")
        if ordinal is None or not call_id:
            acc.protocol_invalid = True
            return
        notify_streamed_tool_call(
            sink,
            StreamedToolCall(
                calls[0],
                call_id,
                ordinal,
                provider_item_id=acc.provider_item_ids.get(key),
            ),
        )

    @classmethod
    async def _iter_sse_events(cls, raw_lines):
        data_parts: list[str] = []
        event_type: str | None = None
        async for raw in raw_lines:
            line = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else raw
            line = line.rstrip("\n").rstrip("\r")
            if line == "":
                event = cls._parse_sse_payload(data_parts, event_type)
                data_parts = []
                event_type = None
                if event is not None:
                    yield event
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                event_type = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_parts.append(line[len("data:"):].lstrip())
        event = cls._parse_sse_payload(data_parts, event_type)
        if event is not None:
            yield event

    @staticmethod
    def _parse_sse_payload(data_parts: list[str], event_type: str | None) -> dict[str, Any] | None:
        if not data_parts:
            return None
        payload = "".join(data_parts)
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            return None
        if isinstance(event, dict):
            event.setdefault("type", event_type)
            return event
        return None

    # --- transport plumbing ----------------------------------------------------

    async def _get_client(self):
        loop = asyncio.get_running_loop()
        if self._client is None or self._client_loop is not loop:
            from agent_core.providers.http_policy import http_client
            self._client = http_client(self._transport)
            self._client_loop = loop
        return self._client

    async def _request_with_retry(
        self,
        op,
        *,
        model: str | None = None,
        scope: ExecutionScope | None = None,
    ):
        attempt = 0
        while True:
            try:
                async with provider_attempt(scope):
                    result = op()
                    return await scope.run_awaitable(result) if scope is not None else await result
            except httpx.HTTPStatusError as exc:
                response = exc.response
                code = response.status_code
                text = response.text
                if code in _RETRYABLE_STATUS and attempt < self.max_retries:
                    delay = self._retry_delay(attempt, self._parse_retry_after(response.headers.get("Retry-After")))
                    self._announce_retry(attempt, delay, f"HTTP {code}")
                    if scope is None:
                        await asyncio.sleep(delay)
                    else:
                        await scope.sleep(delay)
                    attempt += 1
                    continue
                raise self._http_error(code, text, model=model) from exc
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                if attempt < self.max_retries:
                    delay = self._retry_delay(attempt, None)
                    self._announce_retry(attempt, delay, f"{type(exc).__name__}: {exc}")
                    if scope is None:
                        await asyncio.sleep(delay)
                    else:
                        await scope.sleep(delay)
                    attempt += 1
                    continue
                raise LLMTransientError(
                    f"Network error talking to the OpenAI Responses API after {attempt + 1} "
                    f"attempt(s): {type(exc).__name__}: {exc}"
                ) from exc

    @staticmethod
    def _http_error(code: int, text: str, *, model: str | None = None) -> Exception:
        if is_context_overflow(code, text):
            return LLMContextTooLongError(f"OpenAI Responses context overflow: {text[:300]}")
        if code in _RETRYABLE_STATUS:
            return LLMTransientError(f"OpenAI Responses API error {code} after retries: {text[:300]}")
        info = parse_openai_error(text)
        return RuntimeError(format_openai_error("OpenAI Responses", model, code, info))

    def _retry_delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, _MAX_RETRY_AFTER)
        cap = min(self.max_backoff, self.initial_backoff * (self.backoff_multiplier ** attempt))
        return self._rng.uniform(0, cap)

    @staticmethod
    def _parse_retry_after(value: str | None) -> float | None:
        if not value:
            return None
        value = value.strip()
        from agent_core.providers.http_policy import retry_seconds

        seconds = retry_seconds(value)
        if seconds is not None:
            return seconds
        return None

    def _announce_retry(self, attempt: int, delay: float, cause: str) -> None:
        if self._on_retry is None:
            return
        self._on_retry(
            f"[retry] OpenAI Responses request failed ({cause}); "
            f"retrying in {delay:.1f}s (attempt {attempt + 1}/{self.max_retries})"
        )
