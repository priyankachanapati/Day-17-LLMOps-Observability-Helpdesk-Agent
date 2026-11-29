"""Token counting for context budgeting.

gpt-oss models use the o200k_harmony encoding (tiktoken). Chat messages also carry a few formatting tokens each
(role markers), so message counts add MESSAGE_OVERHEAD per message. These are estimates: the exact prompt size is the
`prompt_tokens` the API reports, which the budget script compares against (results/phase2/context-budget.json).
"""

from __future__ import annotations

import json
from functools import lru_cache

import tiktoken

ENCODING = "o200k_harmony"
MESSAGE_OVERHEAD = 4


@lru_cache(maxsize=1)
def _enc():
    return tiktoken.get_encoding(ENCODING)


def count_text(text: str) -> int:
    return len(_enc().encode(text or "", disallowed_special=()))


def message_text(m: dict) -> str:
    parts = [m.get("content") or ""]
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function", {})
        parts.append(f"{fn.get('name', '')} {fn.get('arguments', '')}")
    return "\n".join(parts)


def count_messages(messages: list[dict]) -> int:
    return sum(count_text(message_text(m)) + MESSAGE_OVERHEAD for m in messages)


def count_tools(tool_schemas: list[dict]) -> int:
    return count_text(json.dumps(tool_schemas))
