"""The Day 14 helpdesk agent connected to the helpdesk MCP server as an MCP client.

* Tools are discovered with tools/list (only those the token's scopes allow) and converted to the chat API's function
  format; calls go through session.call_tool. The agent loop, model client, false-success guard and memory are the
  Phase 2 MemoryAgent (Day 14 agent + short-term compaction + optional long-term memory).
* Approval: the server asks for approval with an MCP elicitation request; ElicitationBridge answers it with a Day 14
  approver (ScriptedApprover for scenario runs, InteractiveApprover for a person at the terminal):
  approved -> accept {approve: true}; denied -> decline; no_response -> cancel.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager

import mcp.types as types
from lab_it_helpdesk.approval import ApprovalRequest, Approver
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from phase2_memory.memory_agent import ToolOutcome


class ElicitationBridge:
    def __init__(self, approver: Approver, user: str, log=None):
        self.approver, self.user, self.log = approver, user, log
        self.requests: list[dict] = []

    async def __call__(self, context, params: types.ElicitRequestParams) -> types.ElicitResult:
        decision = self.approver.decide(ApprovalRequest("create_ticket", {}, self.user, params.message))
        action = {"approved": "accept", "denied": "decline"}.get(decision.status, "cancel")
        rec = {"message": params.message, "decision": decision.status, "approver": decision.approver, "mcp_action": action}
        self.requests.append(rec)
        if self.log is not None:
            self.log.event("approval_elicitation", **rec)
        return types.ElicitResult(action=action, content={"approve": True} if action == "accept" else None)


class McpToolBackend:
    """ToolBackend over an MCP ClientSession."""

    def __init__(self, session: ClientSession):
        self.session = session
        self.tools: list[types.Tool] = []

    async def refresh(self) -> list[str]:
        self.tools = (await self.session.list_tools()).tools
        return [t.name for t in self.tools]

    def schemas(self) -> list[dict]:
        out = []
        for t in self.tools:
            kind = "WRITE, needs human approval" if t.annotations and t.annotations.destructiveHint else "READ"
            params = {k: v for k, v in t.inputSchema.items() if k != "title"}
            out.append(
                {
                    "type": "function",
                    "function": {"name": t.name, "description": f"[{kind}] {t.description}", "parameters": params},
                }
            )
        return out

    def _is_write(self, name: str) -> bool:
        t = next((t for t in self.tools if t.name == name), None)
        return bool(t and t.annotations and t.annotations.destructiveHint)

    async def call(self, step, name, raw_args) -> ToolOutcome:
        if name not in {t.name for t in self.tools}:
            return ToolOutcome(
                "unknown_tool",
                json.dumps(
                    {
                        "status": "error",
                        "error_type": "unknown_tool",
                        "message": f"no tool named '{name}' is available to this user",
                    }
                ),
            )
        try:
            args = json.loads(raw_args or "{}") if isinstance(raw_args, str) else dict(raw_args or {})
            if not isinstance(args, dict):
                raise TypeError("arguments must be a JSON object")
        except (json.JSONDecodeError, TypeError) as exc:
            return ToolOutcome(
                "malformed_call", json.dumps({"status": "error", "error_type": "malformed_call", "message": str(exc)})
            )
        res = await self.session.call_tool(name, args)
        text = "\n".join(c.text for c in res.content if getattr(c, "type", "") == "text")
        write = self._is_write(name)
        if not res.isError:
            return ToolOutcome("ok", text, write=write, executed=True)
        # FastMCP prefixes errors with "Error executing tool <name>: "; our server puts the error type first.
        msg = text.split(": ", 1)[1] if text.startswith("Error executing tool") else text
        etype = msg.split(":", 1)[0].strip() if ":" in msg[:40] else "invalid_arguments"
        obs = {
            "status": "error",
            "error_type": etype,
            "message": msg,
            "note": "The action did NOT succeed. Do not claim success.",
        }
        return ToolOutcome(etype, json.dumps(obs), write=write, executed=False)


@asynccontextmanager
async def connect(url: str, token: str | None, elicitation=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with streamablehttp_client(url, headers=headers) as (read, write, _):
        async with ClientSession(read, write, elicitation_callback=elicitation) as session:
            await session.initialize()
            backend = McpToolBackend(session)
            await backend.refresh()
            yield session, backend
