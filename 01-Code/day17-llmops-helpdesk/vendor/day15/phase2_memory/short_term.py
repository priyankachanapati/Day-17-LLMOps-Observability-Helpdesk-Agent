"""Short-term memory: the last N turns verbatim + a running summary of everything older (conversation compaction).

A *turn* is every message produced for one user request: the user message, assistant tool-call messages, the tool
results and the final assistant answer. Turns are folded into the summary whole, so an assistant tool call is never
separated from its tool result (the chat API rejects orphaned tool messages).

Compaction triggers (checked after each turn):
  * more than ``max_turns`` turns are held, or
  * the held turns exceed ``max_tokens`` (estimated with tiktoken) - then the oldest turns are folded until the
    history fits again (the newest turn is always kept).
The summarizer receives the previous summary plus the turns being folded and returns the new summary (running summary).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

from .tokens import count_messages, count_text

Summarizer = Callable[[str, str], str]  # (previous_summary, transcript_of_folded_turns) -> new summary


FALLBACK_CHARS = 800
TOOL_OUTPUT_CHARS = 1200  # was 400 in the official Phase 2 run (see docs): long ticket updates were cut off


def render_turns(turns: list[list[dict]]) -> str:
    """Plain-text transcript of turns for the summarizer (tool output is shown as data, truncated)."""
    lines = []
    for turn in turns:
        for m in turn:
            role = m["role"]
            if role == "user":
                lines.append(f"User: {m['content']}")
            elif role == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    lines.append(f"Assistant called {tc['function']['name']}({tc['function']['arguments']})")
            elif role == "tool":
                content = m["content"]
                try:
                    data = json.loads(content)
                    content = json.dumps(data)[:TOOL_OUTPUT_CHARS]
                except (json.JSONDecodeError, TypeError):
                    content = str(content)[:TOOL_OUTPUT_CHARS]
                lines.append(f"Tool result (data): {content}")
            elif role == "assistant":
                lines.append(f"Assistant: {m.get('content', '')}")
    return "\n".join(lines)


@dataclass
class CompactionEvent:
    folded_turns: int
    turns_before: int
    turns_after: int
    history_tokens_before: int
    history_tokens_after: int
    summary_tokens: int
    summary: str
    reason: str


@dataclass
class ShortTermMemory:
    summarizer: Summarizer
    max_turns: int = 4
    max_tokens: int = 3000
    turns: list[list[dict]] = field(default_factory=list)
    summary: str = ""
    events: list[CompactionEvent] = field(default_factory=list)

    def __post_init__(self):
        if self.max_turns < 1:
            raise ValueError("max_turns must be at least 1")

    def history(self) -> list[dict]:
        return [m for t in self.turns for m in t]

    def history_tokens(self) -> int:
        return count_messages(self.history())

    def add_turn(self, messages: list[dict]) -> CompactionEvent | None:
        if not messages or messages[0]["role"] != "user":
            raise ValueError("a turn must start with the user message")
        self.turns.append(list(messages))
        return self.compact()

    def _needs_compaction(self) -> str | None:
        if len(self.turns) > self.max_turns:
            return f"more than {self.max_turns} turns"
        if len(self.turns) > 1 and self.history_tokens() > self.max_tokens:
            return f"history over {self.max_tokens} tokens"
        return None

    def compact(self) -> CompactionEvent | None:
        reason = self._needs_compaction()
        if not reason:
            return None
        before_turns, before_tokens = len(self.turns), self.history_tokens()
        folded: list[list[dict]] = []
        while self._needs_compaction():
            folded.append(self.turns.pop(0))
        transcript = render_turns(folded)
        new_summary = (self.summarizer(self.summary, transcript) or "").strip()
        fallback = not new_summary
        if fallback:  # never let an empty summarizer reply wipe the memory (seen in lab run 2): keep and append
            new_summary = (
                (self.summary + "\n" if self.summary else "") + "Earlier turns (not summarised): " + transcript[:FALLBACK_CHARS]
            )
        self.summary = new_summary
        ev = CompactionEvent(
            len(folded),
            before_turns,
            len(self.turns),
            before_tokens,
            self.history_tokens(),
            count_text(self.summary),
            self.summary,
            reason + (" (summarizer returned nothing: fallback kept the previous summary)" if fallback else ""),
        )
        self.events.append(ev)
        return ev
