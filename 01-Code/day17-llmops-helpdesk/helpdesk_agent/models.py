"""Model clients with tracing.

* GroqChatModel - the Day 14 GroqModel call (same messages, tools, tool_choice, temperature 0, 1024 max completion
  tokens) plus two Day 17 additions: an optional ``reasoning_effort`` (cost/latency optimisation) and detailed usage
  (cached prompt tokens, reasoning tokens, Groq server timings) and the rate-limit headers of every response.
  ``max_retries`` defaults to 2 like Day 14; the benchmark uses 0 so that no hidden SDK retry/back-off wait is ever
  counted as latency (see perf/benchmark.py: requests are paced from the rate-limit headers instead).
* TracedModel   - wraps ANY model with ``next(messages, tools) -> ModelTurn`` (GroqChatModel or the Day 14 ScriptedModel)
  and records one OpenTelemetry LLM span per call: model, invocation parameters, input/output messages, token counts,
  estimated cost, latency, status. It also accumulates per-request usage for the run records.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from lab_it_helpdesk.models import ModelError, ModelTurn, ToolCall, assistant_message

from . import telemetry as tm
from .pricing import estimate_cost

DEFAULT_MODEL = "openai/gpt-oss-120b"
RATE_LIMIT = {"remaining_tokens": None, "reset_tokens_s": 0.0, "updated": 0.0}  # shared: one API key, one limit


def redact(text: str) -> str:
    """Remove account identifiers that Groq puts in error messages (organisation id) before they reach logs/spans."""
    import re

    return re.sub(r"org_[A-Za-z0-9]+", "org_<redacted>", text)


def parse_duration(text: str | None) -> float:
    """Groq reset headers look like '10.072s', '1m2.5s', '2h15m21.6s' or '250ms'."""
    import re

    if not text:
        return 0.0
    total = 0.0
    for value, unit in re.findall(r"([0-9.]+)(ms|h|m|s)", text):
        total += float(value) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit]
    return total


class GroqChatModel:
    provider = "groq"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        max_completion_tokens: int = 1024,
        max_retries: int = 2,
    ):
        from groq import Groq

        if not os.getenv("GROQ_API_KEY"):
            raise ModelError("GROQ_API_KEY is not set (create .env from .env.example or set DAY17_ENV_FILE)")
        self.client = Groq(max_retries=max_retries, timeout=60)
        self.max_retries = max_retries
        self.name, self.temperature = model, temperature
        self.reasoning_effort, self.max_completion_tokens = reasoning_effort, max_completion_tokens

    def invocation(self) -> dict:
        inv = {
            "temperature": self.temperature,
            "max_completion_tokens": self.max_completion_tokens,
            "tool_choice": "auto",
            "sdk_max_retries": self.max_retries,
        }
        if self.reasoning_effort:
            inv["reasoning_effort"] = self.reasoning_effort
        return inv

    def next(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        kwargs = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
        try:
            raw = self.client.chat.completions.with_raw_response.create(
                model=self.name,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=self.temperature,
                max_completion_tokens=self.max_completion_tokens,
                **kwargs,
            )
            resp = raw.parse()
        except Exception as exc:  # noqa: BLE001 - API / rate limit / invalid tool-call generation
            raise ModelError(f"{type(exc).__name__}: {redact(str(exc))[:300]}") from exc
        h = raw.headers
        if h.get("x-ratelimit-remaining-tokens") is not None:
            RATE_LIMIT.update(
                remaining_tokens=int(float(h["x-ratelimit-remaining-tokens"])),
                reset_tokens_s=parse_duration(h.get("x-ratelimit-reset-tokens")),
                updated=time.time(),
            )
        msg = resp.choices[0].message
        u = resp.usage
        ptd, ctd = getattr(u, "prompt_tokens_details", None), getattr(u, "completion_tokens_details", None)
        usage = {
            "prompt_tokens": u.prompt_tokens,
            "completion_tokens": u.completion_tokens,
            "cached_tokens": int(getattr(ptd, "cached_tokens", 0) or 0),
            "reasoning_tokens": getattr(ctd, "reasoning_tokens", None),
            "groq_total_time_s": getattr(u, "total_time", None),
            "groq_queue_time_s": getattr(u, "queue_time", None),
            "finish_reason": resp.choices[0].finish_reason,
            "response_id": resp.id,
            "ratelimit_remaining_tokens": RATE_LIMIT["remaining_tokens"],
        }
        calls = [ToolCall(tc.id, tc.function.name, tc.function.arguments) for tc in (msg.tool_calls or [])]
        return ModelTurn(text=msg.content or "", tool_calls=calls, usage=usage)


@dataclass
class UsageTotals:
    model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    llm_ms: float = 0.0
    calls: list[dict] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict:
        return {
            "model_calls": self.model_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cached_tokens": self.cached_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "llm_ms": round(self.llm_ms, 1),
        }


class TracedModel:
    """Tracing wrapper; ``reset()`` starts the per-request usage counters."""

    def __init__(self, inner, provider: str | None = None):
        self.inner = inner
        self.name = getattr(inner, "name", "unknown")
        self.provider = provider or getattr(inner, "provider", "scripted")
        self.totals = UsageTotals()

    def reset(self) -> UsageTotals:
        self.totals = UsageTotals()
        return self.totals

    def next(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        inv = self.inner.invocation() if hasattr(self.inner, "invocation") else {}
        with tm.tracer().start_as_current_span(f"llm.chat {self.name}") as span:
            span.set_attribute("openinference.span.kind", tm.LLM)
            span.set_attribute("input.value", tm.clip(messages[-1].get("content") or "(tool results)"))
            span.set_attributes(tm.message_attributes("llm.input_messages", messages))
            span.set_attribute("llm.tools.count", len(tools))
            t0 = time.perf_counter()
            try:
                turn = self.inner.next(messages, tools)
            except ModelError as exc:
                span.set_attribute("llm.model_name", self.name)
                span.set_attribute("llm.provider", self.provider)
                tm.mark_error(span, str(exc), exc)
                raise
            ms = (time.perf_counter() - t0) * 1000
            u = turn.usage or {}
            p, c, cached = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)), int(u.get("cached_tokens", 0))
            cost = estimate_cost(self.name, p, c, cached)
            span.set_attributes(
                tm.llm_attributes(
                    model=self.name,
                    provider=self.provider,
                    invocation=inv,
                    prompt_tokens=p,
                    completion_tokens=c,
                    cached_tokens=cached,
                    reasoning_tokens=u.get("reasoning_tokens"),
                    cost=cost,
                )
            )
            span.set_attributes(tm.message_attributes("llm.output_messages", [assistant_message(turn)]))
            span.set_attribute("output.value", tm.clip(turn.text or ", ".join(tc.name for tc in turn.tool_calls)))
            span.set_attribute("llm.latency_ms", round(ms, 1))
            span.set_attribute("llm.tool_calls.count", len(turn.tool_calls))
            if u.get("finish_reason"):
                span.set_attribute("llm.finish_reason", str(u["finish_reason"]))
            if u.get("groq_total_time_s") is not None:
                span.set_attribute("groq.total_time_s", float(u["groq_total_time_s"]))
            t = self.totals
            t.model_calls += 1
            t.prompt_tokens, t.completion_tokens, t.cached_tokens = (
                t.prompt_tokens + p,
                t.completion_tokens + c,
                t.cached_tokens + cached,
            )
            t.reasoning_tokens += int(u.get("reasoning_tokens") or 0)
            t.cost_usd += cost.total_usd if cost else 0.0
            t.llm_ms += ms
            t.calls.append({"prompt_tokens": p, "completion_tokens": c, "cached_tokens": cached, "ms": round(ms, 1)})
            return turn
