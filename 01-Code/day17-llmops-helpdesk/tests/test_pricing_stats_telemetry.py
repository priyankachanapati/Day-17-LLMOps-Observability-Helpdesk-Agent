"""Pricing, percentile definition and trace-context propagation primitives."""

from __future__ import annotations

import json

import pytest
from opentelemetry import trace

from helpdesk_agent import telemetry as tm
from helpdesk_agent.pricing import PRICES, estimate_cost
from perf.stats import percentile, summary


def test_documented_groq_prices():
    p = PRICES["openai/gpt-oss-120b"]
    assert (p.input, p.output, p.cached_input) == (0.15, 0.60, 0.075)
    assert PRICES["openai/gpt-oss-20b"].input == 0.075


def test_cost_of_one_call_and_cached_discount():
    c = estimate_cost("openai/gpt-oss-120b", prompt_tokens=2000, completion_tokens=150)
    assert c.prompt_usd == pytest.approx(0.0003) and c.completion_usd == pytest.approx(0.00009)
    assert c.total_usd == pytest.approx(0.00039)
    cached = estimate_cost("openai/gpt-oss-120b", 2000, 150, cached_tokens=1000)
    assert cached.prompt_usd == pytest.approx((1000 * 0.15 + 1000 * 0.075) / 1e6)
    assert estimate_cost("openai/gpt-oss-120b", 10, 0, cached_tokens=99).prompt_usd == pytest.approx(10 * 0.075 / 1e6)


def test_unknown_model_has_no_cost():
    assert estimate_cost("scripted-mock", 100, 10) is None


@pytest.mark.parametrize(
    "values,p,expected",
    [([1, 2, 3, 4, 5], 50, 3.0), ([1, 2, 3, 4, 5], 95, 4.8), (list(range(1, 31)), 95, 28.55), ([7], 95, 7.0), ([], 95, None)],
)
def test_percentile_linear_interpolation(values, p, expected):
    assert percentile(values, p) == (None if expected is None else pytest.approx(expected, abs=0.051))


def test_summary():
    s = summary([100, 300, 200])
    assert s == {"n": 3, "mean": 200.0, "p50": 200.0, "p95": 290.0, "min": 100.0, "max": 300.0}


def test_traceparent_injected_and_extracted(collector):
    with tm.tracer().start_as_current_span("client") as span:
        meta = tm.inject_meta()
        tid = span.get_span_context().trace_id
    assert meta["traceparent"].startswith("00-") and format(tid, "032x") in meta["traceparent"]
    with tm.attached_from_meta(meta), tm.tracer().start_as_current_span("server") as child:
        assert child.get_span_context().trace_id == tid
    server = next(s for s in collector.get_finished_spans() if s.name == "server")
    client = next(s for s in collector.get_finished_spans() if s.name == "client")
    assert server.parent.span_id == client.context.span_id


def test_no_meta_means_new_trace_and_bad_keys_are_ignored(collector):
    with tm.attached_from_meta({"progressToken": 3, "evil": "x"}), tm.tracer().start_as_current_span("alone"):
        assert trace.get_current_span().get_span_context().trace_id != 0
    assert next(x for x in collector.get_finished_spans() if x.name == "alone").parent is None


def test_jsonl_exporter_writes_ids_and_attributes(tmp_path):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    path = tmp_path / "spans.jsonl"
    prov = TracerProvider()
    prov.add_span_processor(SimpleSpanProcessor(tm.JsonlSpanExporter(path)))
    with prov.get_tracer("t").start_as_current_span("x") as sp:
        sp.set_attribute("openinference.span.kind", "LLM")
    rec = json.loads(path.read_text())
    assert len(rec["trace_id"]) == 32 and len(rec["span_id"]) == 16 and rec["kind"] == "LLM" and rec["duration_ms"] >= 0


def test_llm_attributes_follow_openinference_and_genai_names():
    cost = estimate_cost("openai/gpt-oss-120b", 100, 10)
    a = tm.llm_attributes(
        model="openai/gpt-oss-120b",
        provider="groq",
        invocation={"temperature": 0},
        prompt_tokens=100,
        completion_tokens=10,
        cached_tokens=0,
        reasoning_tokens=4,
        cost=cost,
    )
    assert a["llm.token_count.total"] == 110 and a["gen_ai.usage.input_tokens"] == 100 and a["llm.provider"] == "groq"
    assert a["llm.cost.total"] == pytest.approx(cost.total_usd) and a["llm.token_count.completion_details.reasoning"] == 4
