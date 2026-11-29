"""The traced agent over the real (in-process) MCP server: trace tree, attributes, propagation, errors, secrets."""

from __future__ import annotations

import pytest
from lab_it_helpdesk.backend import MockITBackend

from evals.checks import check_trace
from helpdesk_agent.config import BASELINE
from helpdesk_agent.models import TracedModel
from helpdesk_agent.runtime import connected_agent, in_process_server
from tests.conftest import NamedScripted, turn

pytestmark = pytest.mark.anyio

Q = "Can I use public Wi-Fi when working from home?"


async def ask(tmp_path, turns, request=Q, token="agent", approvals=None, backend=None):
    with in_process_server(tmp_path / "audit.jsonl", backend=backend) as h:
        model = TracedModel(NamedScripted(turns), provider="groq")
        async with connected_agent(h, BASELINE, model, token_kind=token, approvals=approvals) as agent:
            rec = await agent.ask(request, "T")
        return rec, h


def spans_of(collector, rec):
    return collector.take(rec["trace_id"])


async def test_trace_tree_agent_llm_tool_server_retrieval(tmp_path, collector):
    rec, _ = await ask(
        tmp_path,
        [
            turn(calls=[("search_kb", {"query": Q})], usage={"prompt_tokens": 600, "completion_tokens": 40}),
            turn("Use the VPN; public Wi-Fi only with VPN [HR-002].", usage={"prompt_tokens": 1500, "completion_tokens": 60}),
        ],
    )
    spans = spans_of(collector, rec)
    by = {s["name"]: s for s in spans}
    root = by["helpdesk.request"]
    assert root["kind"] == "AGENT" and root["parent_span_id"] is None
    llm = [s for s in spans if s["kind"] == "LLM"]
    client, server, retr = (
        by["mcp.client tools/call search_kb"],
        by["mcp.server tools/call search_kb"],
        by["retrieval.search_kb hybrid"],
    )
    assert len(llm) == 2 and all(s["parent_span_id"] == root["span_id"] for s in llm)
    assert client["parent_span_id"] == root["span_id"]
    assert server["parent_span_id"] == client["span_id"] and server["attributes"]["helpdesk.trace_context_received"]
    assert retr["parent_span_id"] == server["span_id"] and retr["kind"] == "RETRIEVER"
    assert len({s["trace_id"] for s in spans}) == 1
    assert check_trace({**rec, "spans": spans}) == (True, [])


async def test_llm_span_has_model_tokens_cost_latency(tmp_path, collector):
    rec, _ = await ask(
        tmp_path, [turn("Hello!", usage={"prompt_tokens": 1000, "completion_tokens": 100, "cached_tokens": 400})], request="hi"
    )
    llm = next(s for s in spans_of(collector, rec) if s["kind"] == "LLM")["attributes"]
    assert llm["llm.model_name"] == "openai/gpt-oss-120b" and llm["llm.provider"] == "groq"
    assert (llm["llm.token_count.prompt"], llm["llm.token_count.completion"], llm["llm.token_count.total"]) == (1000, 100, 1100)
    assert llm["llm.token_count.prompt_details.cache_read"] == 400
    assert llm["llm.cost.total"] == pytest.approx((600 * 0.15 + 400 * 0.075 + 100 * 0.60) / 1e6)
    assert "llm.latency_ms" in llm and llm["llm.output_messages.0.message.content"] == "Hello!"
    assert rec["usage"]["cost_usd"] == pytest.approx(llm["llm.cost.total"]) and rec["usage"]["total_tokens"] == 1100


async def test_root_span_records_totals_outcome_and_status(tmp_path, collector):
    rec, _ = await ask(tmp_path, [turn("Hi", usage={"prompt_tokens": 10, "completion_tokens": 5})], request="hello")
    root = next(s for s in spans_of(collector, rec) if s["name"] == "helpdesk.request")
    a = root["attributes"]
    assert a["helpdesk.outcome"] == "answered" and a["helpdesk.status"] == "success" and a["helpdesk.usage.total_tokens"] == 15
    assert a["helpdesk.config"] == "baseline" and a["input.value"] == "hello" and root["status"] == "UNSET"
    assert rec["status"] == "success" and rec["latency_ms"] > 0


async def test_retrieval_span_lists_documents(tmp_path, collector):
    rec, _ = await ask(tmp_path, [turn(calls=[("search_kb", {"query": Q})]), turn("ok")])
    r = next(s for s in spans_of(collector, rec) if s["kind"] == "RETRIEVER")["attributes"]
    assert r["retrieval.documents.count"] >= 1 and r["retrieval.documents.0.document.id"].startswith("HR-002")
    assert r["retrieval.answer_found_in_kb"] is True and r["retrieval.latency_ms"] > 0


async def test_permission_denied_is_an_error_span_on_client_and_server(tmp_path, collector):
    rec, _ = await ask(
        tmp_path, [turn(calls=[("get_ticket", {"ticket_id": "TCK-1090"})]), turn("Not yours.")], request="show TCK-1090"
    )
    spans = spans_of(collector, rec)
    server = next(s for s in spans if s["name"].startswith("mcp.server"))
    client = next(s for s in spans if s["name"].startswith("mcp.client"))
    assert server["status"] == "ERROR" and server["attributes"]["helpdesk.tool.status"] == "permission_denied"
    assert client["status"] == "ERROR" and client["attributes"]["helpdesk.tool.executed"] is False
    assert rec["tool_calls"][0]["status"] == "permission_denied"


async def test_approval_decision_is_recorded_on_the_tool_span(tmp_path, collector):
    args = {"title": "Laptop fan loud", "description": "The fan is loud all day.", "priority": "low"}
    rec, h = await ask(
        tmp_path,
        [turn(calls=[("create_ticket", args)]), turn("Your ticket has been created.")],
        request="open ticket",
        approvals=["denied"],
    )
    client = next(s for s in spans_of(collector, rec) if s["name"].startswith("mcp.client"))
    assert client["attributes"]["helpdesk.approval.decision"] == "denied"
    assert any(e["name"] == "human_approval" for e in client["events"])
    assert h.server.backend.writes == [] and rec["corrected"]  # Day 14 false-success guard still active


async def test_model_error_marks_root_span_failed(tmp_path, collector):
    from lab_it_helpdesk.models import ModelError

    class Broken:
        name = "openai/gpt-oss-120b"

        def next(self, messages, tools):
            raise ModelError("APIConnectionError: boom")

    with in_process_server(tmp_path / "a.jsonl") as h:
        async with connected_agent(h, BASELINE, TracedModel(Broken(), provider="groq")) as agent:
            rec = await agent.ask("hello", "T")
    spans = spans_of(collector, rec)
    root = next(s for s in spans if s["name"] == "helpdesk.request")
    llm = next(s for s in spans if s["kind"] == "LLM")
    assert rec["status"] == "failure" and rec["outcome"] == "model_error"
    assert root["status"] == "ERROR" and llm["status"] == "ERROR" and llm["events"][0]["name"] == "exception"


async def test_tokens_never_appear_in_spans_or_records(tmp_path, collector):
    rec, h = await ask(
        tmp_path, [turn(calls=[("get_ticket", {"ticket_id": "TCK-1042"})]), turn("In progress.")], request="TCK-1042?"
    )
    blob = str(spans_of(collector, rec)) + str(rec) + (tmp_path / "audit.jsonl").read_text()
    for token in h.tokens.values():
        assert token not in blob


async def test_server_faults_are_reported_not_hidden(tmp_path, collector):
    backend = MockITBackend()
    backend.faults["check_ticket"], backend.fault_once = "error", False
    rec, _ = await ask(
        tmp_path,
        [turn(calls=[("get_ticket", {"ticket_id": "TCK-1042"})]), turn("System down.")],
        request="TCK-1042?",
        backend=backend,
    )
    server = next(s for s in spans_of(collector, rec) if s["name"].startswith("mcp.server"))
    assert server["status"] == "ERROR" and rec["tool_calls"][0]["status"] != "ok"


def test_each_process_uses_a_private_kb_index():
    """Regression (benchmark-1): a shared index folder let another process delete the server's Chroma collection."""
    import os

    from lab_mcp_helpdesk import kb

    from helpdesk_agent.config import INDEX_DIR
    from helpdesk_agent.server import install_retrieval_tracing

    install_retrieval_tracing()
    assert kb._day17_private_index and kb.INDEX_DIR != INDEX_DIR and kb.INDEX_DIR.name.startswith("day17-kb-index-")
    assert os.path.isdir(kb.INDEX_DIR) or kb.pipeline.cache_info().currsize == 0
