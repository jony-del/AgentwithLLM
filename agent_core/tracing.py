"""Structured run tracing with a no-op default.

Span points (model call, tool execution, permission evaluation, compaction,
code retrieval) emit through :func:`span`, which is free when no tracer is
configured. ``configure_from_env`` wires OpenTelemetry when the
``opentelemetry-api`` package is installed and ``AGENT_TRACING`` is set
(``console`` for the stdout exporter, or ``otlp`` honouring
``OTEL_EXPORTER_OTLP_*``); everything degrades silently otherwise, so the
library import surface never depends on OTel.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from typing import Any, Iterator, Protocol


class Span(Protocol):
    def set_attribute(self, key: str, value: Any) -> None: ...
    def record_exception(self, exc: BaseException) -> None: ...


class Tracer(Protocol):
    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]: ...


class _NullSpan:
    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def record_exception(self, exc: BaseException) -> None:
        pass


class NullTracer:
    """Zero-cost default: spans are context managers that do nothing."""

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        yield _NullSpan()


_current: Tracer = NullTracer()


def current() -> Tracer:
    return _current


def configure(tracer: Tracer | None) -> None:
    global _current
    _current = tracer if tracer is not None else NullTracer()


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Span]:
    """Open a span on the configured tracer (no-op when unconfigured)."""
    with _current.span(name, **attributes) as handle:
        yield handle


class OtelTracer:
    """Thin adapter over opentelemetry-api; import-guarded."""

    def __init__(self, otel_tracer: Any) -> None:
        self._tracer = otel_tracer

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        with self._tracer.start_as_current_span(name) as otel_span:
            for key, value in attributes.items():
                try:
                    otel_span.set_attribute(key, value)
                except Exception:  # noqa: BLE001 - attribute shape must never break a run
                    pass
            yield otel_span


def configure_from_env() -> bool:
    """Wire OpenTelemetry from AGENT_TRACING / OTEL env vars; False when unavailable."""
    mode = os.environ.get("AGENT_TRACING", "").strip().lower()
    if not mode:
        return False
    try:
        from opentelemetry import trace as otel_trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    except ImportError:
        return False
    provider = TracerProvider(resource=Resource.create({"service.name": "polaris"}))
    if mode == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    elif mode == "otlp":
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        except ImportError:
            return False
    else:
        return False
    otel_trace.set_tracer_provider(provider)
    configure(OtelTracer(otel_trace.get_tracer("polaris")))
    return True
