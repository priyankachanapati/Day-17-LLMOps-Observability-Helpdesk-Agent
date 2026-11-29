"""Start the traced MCP server and build a connected, traced helpdesk agent.

Server modes:
  * in-process (uvicorn thread)  - tests and the deterministic CI eval; same TracerProvider as the agent
  * subprocess                   - live runs; a separate service "helpdesk-mcp-server" exporting its own spans, linked
                                   to the agent's traces through `params._meta.traceparent`
Bearer tokens are generated for each run with `secrets.token_urlsafe` and passed only through the server's environment
or constructor. They are never printed or written to any file.
"""

from __future__ import annotations

import logging
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from lab_it_helpdesk.approval import ScriptedApprover
from lab_mcp_helpdesk.auth import TOKEN_ENV
from lab_mcp_helpdesk.mcp_client_agent import ElicitationBridge, connect

from .agent import HelpdeskAgent, ResponseCache
from .config import PROJECT_ROOT, AgentConfig
from .mcp_tools import TracedMcpBackend
from .models import GroqChatModel, TracedModel


class _DropSessionCloseNoise(logging.Filter):
    """The MCP SDK logs 'Error in standalone SSE' (ClosedResourceError) when a client closes its session normally."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "standalone SSE" not in record.getMessage()


def quiet_logs() -> None:
    logging.getLogger("mcp.server.streamable_http").addFilter(_DropSessionCloseNoise())
    for name in (
        "httpx",
        "mcp.server.streamable_http",
        "mcp.server.lowlevel.server",
        "mcp.server.streamable_http_manager",
        "mcp.client.streamable_http",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)


TOKEN_KINDS = {"agent": "HELPDESK_TOKEN_AGENT", "readonly": "HELPDESK_TOKEN_READONLY", "akumar": "HELPDESK_TOKEN_AKUMAR"}
USERS = {"agent": "jsmith", "readonly": "jsmith", "akumar": "a.kumar"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class ServerHandle:
    url: str
    tokens: dict[str, str]  # token kind -> token (in memory only)
    server: object | None = None  # the in-process server (tests can read backend.writes); None for a subprocess
    audit_log: Path | None = None
    stop: object = field(default=None, repr=False)

    def token(self, kind: str) -> str:
        return self.tokens[TOKEN_KINDS[kind]]


def new_tokens() -> dict[str, str]:
    return {var: secrets.token_urlsafe(24) for var in TOKEN_ENV}


@contextmanager
def in_process_server(audit_log: Path, backend=None):
    import uvicorn

    from .server import TracedHelpdeskServer

    quiet_logs()
    tokens, port = new_tokens(), free_port()
    server = TracedHelpdeskServer({tokens[v]: p for v, p in TOKEN_ENV.items()}, port=port, backend=backend, audit_log=audit_log)
    uv = uvicorn.Server(uvicorn.Config(server.streamable_http_app(), host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=uv.run, daemon=True)
    th.start()
    for _ in range(200):
        if uv.started:
            break
        time.sleep(0.05)
    try:
        yield ServerHandle(f"http://127.0.0.1:{port}/mcp", tokens, server=server, audit_log=audit_log)
    finally:
        uv.should_exit = True
        th.join(timeout=5)


@contextmanager
def subprocess_server(audit_log: Path, spans_jsonl: Path | None, log_file: Path):
    tokens, port = new_tokens(), free_port()
    env = {**os.environ, **tokens, "HELPDESK_AUDIT_LOG": str(audit_log)}
    if spans_jsonl:
        env["HELPDESK_SPANS_JSONL"] = str(spans_jsonl)
    env.pop("GROQ_API_KEY", None)  # the server never needs the model key
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w") as lf:
        proc = subprocess.Popen(
            [sys.executable, "-m", "helpdesk_agent.server", "--port", str(port)], cwd=PROJECT_ROOT, env=env, stdout=lf, stderr=lf
        )
        url = f"http://127.0.0.1:{port}/mcp"
        try:
            for _ in range(600):  # first start may build the local index
                if proc.poll() is not None:
                    raise RuntimeError(f"MCP server exited early (code {proc.returncode}); see {log_file}")
                try:
                    if httpx.get(url, timeout=0.5).status_code in (401, 405, 406, 400):
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.1)
            yield ServerHandle(url, tokens, audit_log=audit_log)
        finally:
            proc.terminate()  # SIGTERM: uvicorn shuts down; BatchSpanProcessor flushes at exit
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def make_model(config: AgentConfig, scripted=None, max_retries: int = 2) -> TracedModel:
    if scripted is not None:
        return TracedModel(scripted, provider="scripted")
    return TracedModel(
        GroqChatModel(
            config.model,
            reasoning_effort=config.reasoning_effort,
            max_completion_tokens=config.max_completion_tokens,
            max_retries=max_retries,
        )
    )


@asynccontextmanager
async def connected_agent(
    handle: ServerHandle,
    config: AgentConfig,
    model: TracedModel,
    token_kind: str = "agent",
    approvals: list[str] | None = None,
    response_cache: ResponseCache | None = None,
    backend_holder: dict | None = None,
):
    """One MCP session for one agent. `approvals` = the human decisions declared by the scenario (Day 14 rule)."""
    user = USERS[token_kind]
    bridge = ElicitationBridge(ScriptedApprover(list(approvals or [])), user)
    async with connect(handle.url, handle.token(token_kind), bridge) as (session, _plain):
        backend = TracedMcpBackend(
            session, compact_tool_output=config.compact_tool_output, kb_result_cache=config.kb_result_cache, bridge=bridge
        )
        await backend.refresh()
        if backend_holder is not None and config.kb_result_cache and "kb_cache" in backend_holder:
            backend.cache = backend_holder["kb_cache"]  # share the KB cache across sessions of one run
        if backend_holder is not None:
            backend_holder["kb_cache"] = backend.cache
            backend_holder["backend"] = backend
        agent = HelpdeskAgent(config, model, backend, user, response_cache=response_cache)
        agent.bridge = bridge
        yield agent
