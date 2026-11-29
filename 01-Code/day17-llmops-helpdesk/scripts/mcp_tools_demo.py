"""MCP tool registration and invocation, without any model call (evidence script).

    python scripts/mcp_tools_demo.py

Starts the traced helpdesk MCP server (real streamable HTTP + bearer-token auth), then for each token lists the tools it
is offered (tools/list, filtered by scope) and invokes tools directly through the traced MCP client, printing the
result status and the trace tree that the calls produced (client span -> server span -> retrieval span).
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]

from evals.run_eval import SpanCollector  # noqa: E402
from helpdesk_agent import telemetry as tm  # noqa: E402
from helpdesk_agent.config import BASELINE  # noqa: E402
from helpdesk_agent.runtime import connected_agent, in_process_server  # noqa: E402

COLLECTOR = SpanCollector()


def tree(trace_id: str) -> None:
    spans = COLLECTOR.take(trace_id)
    kids: dict = {}
    for s in spans:
        kids.setdefault(s["parent_span_id"], []).append(s)

    def show(parent, depth):
        for s in kids.get(parent, []):
            a = s["attributes"]
            docs = f"{a.get('retrieval.documents.count')} docs" if s["kind"] == "RETRIEVER" else ""
            extra = a.get("helpdesk.tool.status") or docs
            print(f"      {'   ' * depth}└─ {s['name']:<40} {s['kind']:<9} {s['duration_ms']:7.1f} ms  {s['status']:<5} {extra}")
            show(s["span_id"], depth + 1)

    show(None, 0)


async def main() -> None:
    tm.setup_tracing("mcp-tools-demo", otlp_endpoint="", extra_exporters=[COLLECTOR])
    with in_process_server(Path(tempfile.mkdtemp()) / "audit.jsonl") as h:
        print(f"MCP server (FastMCP, streamable HTTP, bearer auth): {h.url}\n")
        print("1) Tool registration - tools/list per token (least privilege: a token only sees tools its scopes allow)")
        for kind in ("agent", "readonly", "akumar"):
            model = None
            async with connected_agent(h, BASELINE, model, token_kind=kind) as agent:
                tools = agent.backend.tools
                desc = ", ".join(f"{t.name}[{'WRITE' if t.annotations.destructiveHint else 'read'}]" for t in tools)
                print(f"   token={kind:<8} user={agent.username:<8} -> {desc}")
        print("\n2) Tool invocation through the traced MCP client (each call is one trace)")
        calls = [
            ("agent", "search_kb", {"query": "Who do I contact about expense claims?"}),
            ("agent", "get_ticket", {"ticket_id": "TCK-1042"}),
            ("agent", "get_ticket", {"ticket_id": "TCK-1090"}),
            ("readonly", "create_ticket", {"title": "Keyboard", "description": "Two keys missing.", "priority": "low"}),
        ]
        for kind, tool, args in calls:
            async with connected_agent(h, BASELINE, None, token_kind=kind) as agent:
                with tm.tracer().start_as_current_span("demo.invoke") as span:
                    span.set_attribute("openinference.span.kind", tm.CHAIN)
                    tid = format(span.get_span_context().trace_id, "032x")
                    out = await agent.backend.call(1, tool, json.dumps(args))
            obs = json.loads(out.observation)
            detail = obs.get("message") or (
                f"{len(obs.get('untrusted_tool_output', {}).get('chunks', []))} chunks"
                if tool == "search_kb"
                else obs.get("untrusted_tool_output", {}).get("status", "")
            )
            print(f"\n   [{kind}] {tool}({json.dumps(args)})")
            print(f"      -> status={out.status} executed={out.executed} :: {str(detail)[:90]}")
            print(f"      trace {tid}")
            tree(tid)


if __name__ == "__main__":
    asyncio.run(main())
