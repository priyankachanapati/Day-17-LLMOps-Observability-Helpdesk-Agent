"""OpenTelemetry tracing for the helpdesk agent and its MCP server.

One TracerProvider per process. Spans go to any combination of:
  * OTLP/gRPC  -> a local Arize Phoenix (UI on http://localhost:6006, OTLP on :4317) when HELPDESK_OTLP_ENDPOINT is set
  * JSONL file -> results/.../spans.jsonl (machine-readable copy used by the eval checks and the dashboard)
  * in-memory  -> unit tests

Attribute conventions: OpenInference (what Phoenix renders: span kind, input/output, model, token counts, cost) plus
the OpenTelemetry GenAI names (gen_ai.*) so any OTel backend can read them. The model's private reasoning text is never
recorded: only the visible reply, tool calls, token counts and timings.

Trace propagation agent -> MCP server: the client injects the W3C `traceparent` of its tool span into the MCP request's
`params._meta`; the server extracts it, so server and retrieval spans join the agent's trace (see server.py).
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

from opentelemetry import context as otel_context
from opentelemetry import propagate, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Status, StatusCode

PROJECT_NAME = "day17-helpdesk-agent"  # Phoenix project
TRACER_NAME = "day17.helpdesk"
MAX_ATTR_CHARS = 4000

# OpenInference span kinds
AGENT, CHAIN, LLM, TOOL, RETRIEVER = "AGENT", "CHAIN", "LLM", "TOOL", "RETRIEVER"

_lock = threading.Lock()
_provider: TracerProvider | None = None


class JsonlSpanExporter(SpanExporter):
    """Appends every finished span as one JSON line (ids in hex, times in ns, all attributes)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock, self.path.open("a") as f:
            for s in spans:
                f.write(json.dumps(span_to_dict(s), default=str) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:  # noqa: D401 - nothing to release
        return None


def span_to_dict(s: ReadableSpan) -> dict:
    ctx = s.get_span_context()
    return {
        "trace_id": format(ctx.trace_id, "032x"),
        "span_id": format(ctx.span_id, "016x"),
        "parent_span_id": format(s.parent.span_id, "016x") if s.parent else None,
        "name": s.name,
        "service": s.resource.attributes.get("service.name"),
        "kind": s.attributes.get("openinference.span.kind"),
        "start_ns": s.start_time,
        "end_ns": s.end_time,
        "duration_ms": round((s.end_time - s.start_time) / 1e6, 3) if s.end_time else None,
        "status": s.status.status_code.name,
        "status_description": s.status.description,
        "attributes": dict(s.attributes),
        "events": [{"name": e.name, "attributes": dict(e.attributes or {})} for e in s.events],
    }


def setup_tracing(
    service_name: str,
    otlp_endpoint: str | None = None,
    jsonl_path: Path | None = None,
    extra_exporters: Sequence[SpanExporter] = (),
    sync_export: bool = False,
) -> TracerProvider:
    """Create (once) the process TracerProvider and attach exporters. Later calls only add exporters."""
    global _provider
    endpoint = otlp_endpoint if otlp_endpoint is not None else os.getenv("HELPDESK_OTLP_ENDPOINT")
    with _lock:
        if _provider is None:
            resource = Resource.create({"service.name": service_name, "openinference.project.name": PROJECT_NAME})
            _provider = TracerProvider(resource=resource)
            trace.set_tracer_provider(_provider)
            if endpoint:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

                # sync_export: the MCP server process is stopped with SIGTERM, which uvicorn re-raises after shutdown,
                # so a batch exporter could lose its last spans; the server therefore exports every span immediately.
                processor = SimpleSpanProcessor if sync_export else BatchSpanProcessor
                _provider.add_span_processor(processor(OTLPSpanExporter(endpoint=endpoint, insecure=True)))
        if jsonl_path is not None:
            _provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(jsonl_path)))
        for exp in extra_exporters:
            _provider.add_span_processor(SimpleSpanProcessor(exp))
    return _provider


def flush() -> None:
    if _provider is not None:
        _provider.force_flush(10_000)


def tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME)


def clip(value, limit: int = MAX_ATTR_CHARS) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[: limit - 15] + "...[truncated]"


def current_ids() -> tuple[str, str]:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")


def mark_error(span: trace.Span, message: str, exc: BaseException | None = None) -> None:
    if exc is not None:
        span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, message[:300]))


# ---------------------------------------------------------------------------------------------- propagation over MCP
def inject_meta() -> dict:
    """W3C trace context of the current span, for MCP `params._meta`."""
    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    return carrier


@contextmanager
def attached_from_meta(meta: dict | None):
    """Make the trace context carried in MCP `params._meta` the current context (no-op when absent)."""
    carrier = {k: v for k, v in (meta or {}).items() if k in ("traceparent", "tracestate") and isinstance(v, str)}
    if not carrier:
        yield
        return
    token = otel_context.attach(propagate.extract(carrier))
    try:
        yield
    finally:
        otel_context.detach(token)


def llm_attributes(
    *,
    model: str,
    provider: str,
    invocation: dict,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
    reasoning_tokens: int | None = None,
    cost=None,
) -> dict:
    attrs = {
        "llm.model_name": model,
        "llm.provider": provider,
        "llm.system": "openai" if provider == "groq" else provider,  # gpt-oss family, OpenAI-compatible API
        "llm.invocation_parameters": json.dumps(invocation),
        "llm.token_count.prompt": prompt_tokens,
        "llm.token_count.completion": completion_tokens,
        "llm.token_count.total": prompt_tokens + completion_tokens,
        "llm.token_count.prompt_details.cache_read": cached_tokens,
        "gen_ai.operation.name": "chat",
        "gen_ai.system": provider,
        "gen_ai.request.model": model,
        "gen_ai.usage.input_tokens": prompt_tokens,
        "gen_ai.usage.output_tokens": completion_tokens,
    }
    if reasoning_tokens is not None:
        attrs["llm.token_count.completion_details.reasoning"] = reasoning_tokens
    if cost is not None:
        attrs |= {
            "llm.cost.prompt": cost.prompt_usd,
            "llm.cost.completion": cost.completion_usd,
            "llm.cost.total": cost.total_usd,
        }
    return attrs


def message_attributes(prefix: str, messages: list[dict], limit_each: int = 1500) -> dict:
    """OpenInference flattened chat messages (role/content and tool calls) for the Phoenix LLM view."""
    out = {}
    for i, m in enumerate(messages):
        out[f"{prefix}.{i}.message.role"] = m.get("role", "")
        if m.get("content"):
            out[f"{prefix}.{i}.message.content"] = clip(m["content"], limit_each)
        for j, tc in enumerate(m.get("tool_calls") or []):
            fn = tc.get("function", {})
            out[f"{prefix}.{i}.message.tool_calls.{j}.tool_call.function.name"] = fn.get("name", "")
            out[f"{prefix}.{i}.message.tool_calls.{j}.tool_call.function.arguments"] = clip(fn.get("arguments", ""), 1000)
    return out
