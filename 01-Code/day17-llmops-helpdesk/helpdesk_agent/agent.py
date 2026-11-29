"""The helpdesk agent with full tracing: one root AGENT span per request.

Trace tree of one request (client process -> server process):

    helpdesk.request                         AGENT   request, user, config, outcome, totals, latency
    ├── llm.chat openai/gpt-oss-120b          LLM     model, tokens, cost, latency, tool calls chosen
    ├── mcp.client tools/call search_kb       TOOL    arguments, status, cache hit, approval
    │   └── mcp.server tools/call search_kb   TOOL    (MCP server) user, status, latency
    │       └── retrieval.search_kb hybrid    RETRIEVER chunk ids, similarities, gate
    └── llm.chat openai/gpt-oss-120b          LLM     final answer

The agent loop itself is the unchanged Day 15 MemoryAgent (Day 14 rules, false-success guard). Day 17 adds tracing
and the optional response cache: an identical (normalised) question that was answered earlier from the knowledge base
alone (only search_kb calls, all ok) is answered from the cache without any model call. Requests that touched tickets,
wrote anything, failed or were corrected are never cached, and the cache key includes the user and the model.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from phase2_memory.memory_agent import MemoryAgent
from phase2_memory.short_term import ShortTermMemory
from phase2_memory.summarizer import RecordingSummarizer

from . import telemetry as tm
from .config import AgentConfig
from .mcp_tools import normalise

HANDLED_OUTCOMES = {"answered", "refused_unavailable_tool"}


@dataclass
class CacheEntry:
    answer: str
    created: float
    source_trace_id: str


@dataclass
class ResponseCache:
    ttl_s: float = 3600.0
    entries: dict[tuple, CacheEntry] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def get(self, key) -> CacheEntry | None:
        e = self.entries.get(key)
        if e and time.time() - e.created <= self.ttl_s:
            self.hits += 1
            return e
        self.misses += 1
        return None

    def put(self, key, answer: str, trace_id: str) -> None:
        self.entries[key] = CacheEntry(answer, time.time(), trace_id)


def cacheable(result) -> bool:
    calls = result.tool_calls
    return (
        result.outcome == "answered"
        and not result.corrected
        and bool(calls)
        and all(c["tool"] == "search_kb" and c["status"] == "ok" for c in calls)
    )


def cacheable_record(rec: dict) -> bool:
    """Same rule as `cacheable`, applied to a saved request record (used when a benchmark run is resumed)."""
    calls = rec.get("tool_calls", [])
    return (
        rec.get("outcome") == "answered"
        and not rec.get("corrected")
        and not rec.get("response_cache_hit")
        and bool(calls)
        and all(c["tool"] == "search_kb" and c["status"] == "ok" for c in calls)
    )


class HelpdeskAgent:
    def __init__(self, config: AgentConfig, model, backend, username: str, response_cache: ResponseCache | None = None):
        self.config, self.model, self.backend, self.username = config, model, backend, username
        self.response_cache = response_cache if config.response_cache else None

    def _key(self, request: str) -> tuple:
        tools = tuple(sorted(t["function"]["name"] for t in self.backend.schemas()))
        return (normalise(request), self.username, self.config.model, tools)

    async def ask(self, request: str, request_id: str = "") -> dict:
        totals = self.model.reset()
        t0 = time.perf_counter()
        with tm.tracer().start_as_current_span("helpdesk.request") as span:
            trace_id, span_id = tm.current_ids()
            span.set_attributes(
                {
                    "openinference.span.kind": tm.AGENT,
                    "input.value": tm.clip(request),
                    "session.id": request_id or trace_id[:12],
                    "user.id": self.username,
                    "helpdesk.request_id": request_id,
                    "helpdesk.config": self.config.name,
                    "helpdesk.config.reasoning_effort": self.config.reasoning_effort or "provider-default",
                    "helpdesk.config.compact_tool_output": self.config.compact_tool_output,
                    "helpdesk.config.response_cache": self.config.response_cache,
                    "helpdesk.config.kb_result_cache": self.config.kb_result_cache,
                }
            )
            rec = {
                "request_id": request_id,
                "trace_id": trace_id,
                "root_span_id": span_id,
                "config": self.config.name,
                "user": self.username,
                "request": request,
                "response_cache_hit": False,
            }
            key = self._key(request) if self.response_cache is not None else None
            hit = self.response_cache.get(key) if key is not None else None
            span.set_attribute("cache.response.hit", bool(hit))
            if hit:
                rec |= {"answer": hit.answer, "outcome": "answered", "tool_calls": [], "steps": 0, "corrected": False}
                rec |= {"response_cache_hit": True, "cache_source_trace_id": hit.source_trace_id}
                span.add_event("response_cache_hit", {"source_trace_id": hit.source_trace_id})
            else:
                agent = MemoryAgent(
                    self.model,
                    self.backend,
                    self.username,
                    ShortTermMemory(RecordingSummarizer(), max_turns=50, max_tokens=10**9),  # single-request tasks
                    max_steps=self.config.max_steps,
                )
                try:
                    r = await agent.chat(request)
                    rec |= {"answer": r.answer, "outcome": r.outcome, "tool_calls": r.tool_calls, "steps": r.steps}
                    rec["corrected"] = r.corrected
                    if key is not None and cacheable(r):
                        self.response_cache.put(key, r.answer, trace_id)
                except Exception as exc:  # noqa: BLE001 - any unexpected failure is recorded, never hidden
                    tm.mark_error(span, f"{type(exc).__name__}: {exc}", exc)
                    rec |= {"answer": "", "outcome": "system_error", "tool_calls": [], "steps": 0, "corrected": False}
                    rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            latency_ms = (time.perf_counter() - t0) * 1000
            rec["usage"] = totals.as_dict()
            rec["latency_ms"] = round(latency_ms, 1)
            # success = the agent completed the request with a reply (incl. a correct refusal); failure = it could not
            # (model/API error, step limit, system error). Whether the reply was RIGHT is the eval suite's job.
            rec["status"] = "success" if rec["outcome"] in HANDLED_OUTCOMES else "failure"
            span.set_attributes(
                {
                    "output.value": tm.clip(rec["answer"]),
                    "helpdesk.outcome": rec["outcome"],
                    "helpdesk.status": rec["status"],
                    "helpdesk.steps": rec["steps"],
                    "helpdesk.tool_calls": ", ".join(f"{c['tool']}:{c['status']}" for c in rec["tool_calls"]),
                    "helpdesk.false_success_corrected": bool(rec["corrected"]),
                    "helpdesk.usage.model_calls": totals.model_calls,
                    "helpdesk.usage.prompt_tokens": totals.prompt_tokens,
                    "helpdesk.usage.completion_tokens": totals.completion_tokens,
                    "helpdesk.usage.total_tokens": totals.total_tokens,
                    "helpdesk.usage.cached_tokens": totals.cached_tokens,
                    "helpdesk.cost_usd": round(totals.cost_usd, 8),
                    "helpdesk.latency_ms": rec["latency_ms"],
                }
            )
            if rec["status"] == "failure" and rec["outcome"] != "system_error":
                tm.mark_error(span, f"outcome={rec['outcome']}")
            return rec
