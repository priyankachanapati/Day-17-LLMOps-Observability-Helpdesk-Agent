"""The Day 15 authenticated helpdesk MCP server, traced (server side of the trace tree).

TracedHelpdeskServer subclasses the unchanged Day 15 HelpdeskServer (vendor/day15/lab_mcp_helpdesk/server.py):
  * every tools/call runs inside a server span "mcp.server tools/call <tool>" whose parent comes from the client's
    W3C traceparent in the MCP request `params._meta` (so server spans join the agent's trace)
  * search_kb's retrieval (Day 13 hybrid BM25 + dense + RRF) runs inside a RETRIEVER span with the retrieved
    chunk ids, policy ids, similarities, gate decision and latency
  * authentication, scopes, ownership, validation and human approval are exactly Day 15's; failures are marked as
    span errors with the server's error type (permission_denied, not_found, approval_denied, ...)
Tokens are never put in spans (the AccessToken holds "<redacted>"); only the principal's user and client id.

    HELPDESK_TOKEN_AGENT=... HELPDESK_TOKEN_READONLY=... python -m helpdesk_agent.server --port 8765
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from lab_mcp_helpdesk import kb
from lab_mcp_helpdesk.auth import tokens_from_env
from lab_mcp_helpdesk.server import HelpdeskServer
from mcp.server.auth.middleware.auth_context import get_access_token

from . import telemetry as tm
from .config import RESULTS

_original_search_kb = kb.search_kb


def traced_search_kb(query: str) -> dict:
    with tm.tracer().start_as_current_span("retrieval.search_kb hybrid") as span:
        span.set_attribute("openinference.span.kind", tm.RETRIEVER)
        span.set_attribute("input.value", tm.clip(query))
        span.set_attribute("retrieval.method", kb.CONFIG.name)
        t0 = time.perf_counter()
        try:
            out = _original_search_kb(query)
        except Exception as exc:
            tm.mark_error(span, f"{type(exc).__name__}: {exc}", exc)
            raise
        span.set_attribute("retrieval.latency_ms", round((time.perf_counter() - t0) * 1000, 2))
        span.set_attribute("retrieval.answer_found_in_kb", bool(out["answer_found_in_kb"]))
        if out["best_dense_similarity"] is not None:
            span.set_attribute("retrieval.best_dense_similarity", out["best_dense_similarity"])
        span.set_attribute("retrieval.documents.count", len(out["chunks"]))
        for i, c in enumerate(out["chunks"]):
            p = f"retrieval.documents.{i}.document"
            span.set_attribute(f"{p}.id", c["chunk_id"])
            span.set_attribute(f"{p}.score", c["dense_similarity"])
            span.set_attribute(f"{p}.content", tm.clip(c["text"], 600))
            span.set_attribute(f"{p}.metadata", json.dumps({"policy_id": c["policy_id"], "section": c["section"]}))
        span.set_attribute("output.value", ", ".join(c["chunk_id"] for c in out["chunks"]) or "(no chunk passed the gate)")
        return out


def install_retrieval_tracing(index_dir: Path | None = None) -> None:
    """Give the Day 15 KB a PRIVATE index folder for this process and wrap its search in a RETRIEVER span (idempotent).

    Each process builds its own Chroma index (from the same 6 policies, deterministic, ~1 s) in a temporary folder that
    is removed at exit. A shared folder is unsafe: the Day 12 vector store deletes and recreates its collection when it
    (re)builds, which invalidated the collection of an MCP server running in another process ("Collection ... does not
    exist") - found in the aborted benchmark-1 while tests ran in parallel.
    """
    if kb.pipeline.cache_info().currsize == 0 and not getattr(kb, "_day17_private_index", False):
        if index_dir is None:
            index_dir = Path(tempfile.mkdtemp(prefix="day17-kb-index-"))  # system temp: SIGTERM-ed servers leave no clutter
            atexit.register(shutil.rmtree, index_dir, True)
        kb.INDEX_DIR = Path(index_dir)
        kb._day17_private_index = True
    kb.search_kb = traced_search_kb


class TracedHelpdeskServer(HelpdeskServer):
    def __init__(self, tokens: dict, port: int = 8765, backend=None, audit_log: Path | None = None):
        install_retrieval_tracing()
        super().__init__(tokens, port=port, backend=backend, audit_log=audit_log)

    async def call_tool(self, name: str, arguments: dict):
        meta = None
        try:
            rc = self.get_context().request_context
            meta = rc.meta.model_dump(exclude_none=True) if rc.meta is not None else None
        except (LookupError, ValueError):  # no request context (direct call in tests)
            meta = None
        with tm.attached_from_meta(meta), tm.tracer().start_as_current_span(f"mcp.server tools/call {name}") as span:
            tok = get_access_token()
            span.set_attributes(
                {
                    "openinference.span.kind": tm.TOOL,
                    "mcp.method.name": "tools/call",
                    "mcp.side": "server",
                    "tool.name": name,
                    "gen_ai.tool.name": name,
                    "tool.parameters": tm.clip(arguments or {}),
                    "input.value": tm.clip(arguments or {}),
                    "helpdesk.user": tok.subject if tok else "",
                    "helpdesk.client_id": tok.client_id if tok else "",
                    "helpdesk.trace_context_received": bool(meta and "traceparent" in meta),
                }
            )
            t0 = time.perf_counter()
            try:
                result = await super().call_tool(name, arguments)
            except Exception as exc:
                msg = str(exc)  # FastMCP: "Error executing tool <name>: <server error type>: <details>"
                inner = msg.split(": ", 1)[1] if msg.startswith("Error executing tool") and ": " in msg else msg
                etype = inner.split(":", 1)[0].strip() if ":" in inner[:40] else type(exc).__name__
                span.set_attribute("helpdesk.tool.status", etype)
                span.set_attribute("server.latency_ms", round((time.perf_counter() - t0) * 1000, 2))
                tm.mark_error(span, inner, exc)
                raise
            span.set_attribute("helpdesk.tool.status", "ok")
            span.set_attribute("server.latency_ms", round((time.perf_counter() - t0) * 1000, 2))
            text = result[0].text if isinstance(result, list | tuple) and result and hasattr(result[0], "text") else result
            span.set_attribute("output.value", tm.clip(text, 1500))
            return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Traced, authenticated helpdesk MCP server (streamable HTTP)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--spans", type=Path, default=os.getenv("HELPDESK_SPANS_JSONL"), help="also write spans to this JSONL")
    args = ap.parse_args(argv)
    tm.setup_tracing("helpdesk-mcp-server", jsonl_path=args.spans, sync_export=True)
    audit = Path(os.getenv("HELPDESK_AUDIT_LOG", RESULTS / "server-audit.jsonl"))
    server = TracedHelpdeskServer(tokens_from_env(), port=args.port, audit_log=audit)
    try:
        server.run("streamable-http")
    finally:
        tm.flush()


if __name__ == "__main__":
    main()
