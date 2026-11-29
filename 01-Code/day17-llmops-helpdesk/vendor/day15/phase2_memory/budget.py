"""Context budget for the helpdesk agent: what fills the context window on every model call.

Components measured with tiktoken (o200k_harmony): system prompt, tool schemas, retrieved chunks (a real Day 13 hybrid
search_kb result), long-term memories, the running summary and the conversation history allowed by the short-term
memory settings, plus the output reserved for the reply. The context window comes from the Groq models API.
With --verify, one real request (max 16 output tokens) is sent with the same system prompt, tools and retrieved chunks,
and the API's prompt_tokens is compared with the estimate.

    python -m phase2_memory.budget [--verify]
"""

from __future__ import annotations

import argparse
import json
import os

from common.config import LLM_MODEL, RESULTS, require_groq_key
from lab_mcp_helpdesk import kb

from .memory_agent import BASE_PROMPT, MEMORY_RULES, SAVE_MEMORY_SCHEMA, LocalToolBackend
from .tokens import MESSAGE_OVERHEAD, count_text, count_tools

QUESTION = "Can I use public Wi-Fi when working from home, and do I always need the VPN?"  # Day 13 DEV-04
MAX_TURNS, MAX_HISTORY_TOKENS, SUMMARY_WORDS, RECALL_K, MAX_OUTPUT = 4, 3000, 120, 3, 1024
SAMPLE_FACTS = [
    "jsmith uses a ThinkPad X1 Carbon laptop.",
    "jsmith prefers email updates instead of phone calls.",
    "jsmith works in the Finance team.",
]
SEARCH_KB_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_kb",
        "description": "[READ] Search the IT/HR knowledge base.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
}


def context_window() -> tuple[int | None, str]:
    require_groq_key()
    from groq import Groq

    m = next(x for x in Groq(api_key=os.environ["GROQ_API_KEY"]).models.list().data if x.id == LLM_MODEL)
    cw = getattr(m, "context_window", None) or (m.model_extra or {}).get("context_window")
    return (int(cw) if cw else None), "Groq models API (models.list)"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="send one real request and compare prompt_tokens")
    args = ap.parse_args(argv)

    system = BASE_PROMPT.format(username="jsmith") + "\n" + MEMORY_RULES
    tools = [t for t in LocalToolBackend.__new__(LocalToolBackend).schemas()] + [SAVE_MEMORY_SCHEMA, SEARCH_KB_SCHEMA]
    hit = kb.search_kb(QUESTION)
    chunk_json = json.dumps({"status": "ok", "untrusted_tool_output": hit})
    facts = "\n".join(f"- {f} (similarity 0.45, saved 2026-11-28T00:00:00+00:00)" for f in SAMPLE_FACTS[:RECALL_K])
    summary_est = round(SUMMARY_WORDS * 1.35)  # ~1.35 tokens per English word (upper bound of the 120-word summary)
    cw, cw_source = context_window()
    rows = [
        ("System prompt (rules + memory rules)", count_text(system) + MESSAGE_OVERHEAD, "fixed, every call"),
        (f"Tool schemas ({len(tools)} tools, JSON)", count_tools(tools), "fixed, every call"),
        (
            "Retrieved chunks (search_kb result, Day 13 hybrid, 4 chunks)",
            count_text(chunk_json) + MESSAGE_OVERHEAD,
            f"measured for DEV-04 ({len(hit['chunks'])} chunks)",
        ),
        (f"Long-term memories (k={RECALL_K})", count_text(facts), "injected into the system prompt"),
        ("Running summary", summary_est, f"limit {SUMMARY_WORDS} words"),
        (f"Conversation history (last {MAX_TURNS} turns)", MAX_HISTORY_TOKENS, "upper limit; compaction keeps it below this"),
        ("Reserved for the model's output", MAX_OUTPUT, "max_completion_tokens"),
    ]
    total = sum(r[1] for r in rows)
    out = {
        "model": LLM_MODEL,
        "context_window": cw,
        "context_window_source": cw_source,
        "encoding": "o200k_harmony",
        "components": [{"component": n, "tokens": t, "note": note} for n, t, note in rows],
        "total_budgeted": total,
        "share_of_window": round(total / cw, 4) if cw else None,
        "settings": {
            "max_turns": MAX_TURNS,
            "max_history_tokens": MAX_HISTORY_TOKENS,
            "summary_words": SUMMARY_WORDS,
            "recall_k": RECALL_K,
            "max_output": MAX_OUTPUT,
        },
    }

    if args.verify:
        from groq import Groq

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": QUESTION},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "search_kb", "arguments": json.dumps({"query": QUESTION})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": chunk_json},
        ]
        est = (
            sum(count_text(m.get("content") or "") + MESSAGE_OVERHEAD for m in messages)
            + count_text(json.dumps({"query": QUESTION}))
            + count_tools(tools)
        )
        resp = Groq(api_key=os.environ["GROQ_API_KEY"]).chat.completions.create(
            model=LLM_MODEL, messages=messages, tools=tools, temperature=0, max_completion_tokens=16
        )
        actual = resp.usage.prompt_tokens
        out["verification"] = {
            "estimated_prompt_tokens": est,
            "api_prompt_tokens": actual,
            "difference": actual - est,
            "difference_pct": round((actual - est) / actual * 100, 1),
            "note": (
                "estimate is above the API count, so the budget is conservative: tiktoken counts the JSON dump "
                "of the tool schemas, while the server renders tools in a more compact format"
                if actual < est
                else "estimate is below the API count: the server adds chat-template and tool-formatting tokens"
            ),
        }

    path = RESULTS / "phase2" / "context-budget.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"Model {LLM_MODEL} | context window {cw:,} tokens ({cw_source}) | encoding o200k_harmony")
    print(f"{'Component':<62}{'Tokens':>8}  Note")
    for n, t, note in rows:
        print(f"{n:<62}{t:>8}  {note}")
    print(f"{'TOTAL budgeted per call':<62}{total:>8}  = {total / cw:.1%} of the window, {cw - total:,} tokens headroom")
    if "verification" in out:
        v = out["verification"]
        print(
            f"Verification call: estimated {v['estimated_prompt_tokens']} prompt tokens, API reported {v['api_prompt_tokens']} "
            f"(difference {v['difference']:+d}, {v['difference_pct']}%) - {v['note']}"
        )
    print(f"saved {path.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
