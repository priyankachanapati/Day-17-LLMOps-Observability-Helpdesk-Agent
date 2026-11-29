"""Server authentication and least-privilege scopes for the helpdesk MCP server.

* Bearer tokens on the streamable-HTTP transport, checked on every request by the SDK's RequireAuthMiddleware through
  StaticTokenVerifier below. Missing or unknown token -> HTTP 401 before any MCP message is processed.
* Each token maps to ONE principal (user + client id) and a minimal scope set. The server only keeps SHA-256 hashes
  of tokens and compares them in constant time; tokens are never logged.
* Scopes: kb:read (search_kb), tickets:read (get_ticket, own tickets only), tickets:write (create_ticket, as the
  token's own user, after human approval).
"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass

from mcp.server.auth.provider import AccessToken, TokenVerifier

KB_READ, TICKETS_READ, TICKETS_WRITE = "kb:read", "tickets:read", "tickets:write"
TOOL_SCOPES = {"search_kb": KB_READ, "get_ticket": TICKETS_READ, "create_ticket": TICKETS_WRITE}


@dataclass(frozen=True)
class Principal:
    name: str  # client id shown in logs, e.g. "agent-jsmith"
    user: str  # the account the token acts for
    scopes: frozenset[str]


# Which env var holds which principal's token. Values are generated per run (never committed).
TOKEN_ENV = {
    "HELPDESK_TOKEN_READONLY": Principal("readonly-jsmith", "jsmith", frozenset({KB_READ, TICKETS_READ})),
    "HELPDESK_TOKEN_AGENT": Principal("agent-jsmith", "jsmith", frozenset({KB_READ, TICKETS_READ, TICKETS_WRITE})),
    "HELPDESK_TOKEN_AKUMAR": Principal("agent-akumar", "a.kumar", frozenset({KB_READ, TICKETS_READ})),
}


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class StaticTokenVerifier(TokenVerifier):
    def __init__(self, tokens: dict[str, Principal]):
        if not tokens:
            raise ValueError("no tokens configured: the server refuses to start without authentication")
        if any(len(t) < 16 for t in tokens):
            raise ValueError("tokens must be at least 16 characters")
        self._by_hash = {_digest(t): p for t, p in tokens.items()}

    async def verify_token(self, token: str) -> AccessToken | None:
        d = _digest(token or "")
        for known, p in self._by_hash.items():
            if hmac.compare_digest(known, d):
                return AccessToken(token="<redacted>", client_id=p.name, scopes=sorted(p.scopes), subject=p.user)
        return None


def tokens_from_env(env=os.environ) -> dict[str, Principal]:
    return {env[var]: p for var, p in TOKEN_ENV.items() if env.get(var)}
