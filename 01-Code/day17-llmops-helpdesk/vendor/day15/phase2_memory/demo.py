"""Run one helpdesk session (one process) with the memory-enabled Day 14 agent and the real model; save the results.

    python -m phase2_memory.demo --name NAME [--store DIR] [--max-turns N] [--max-tokens T] "message 1" "message 2" ...

* --store DIR     long-term memory directory (ChromaDB); omit to run without long-term memory
* --max-turns N   short-term memory keeps the last N turns; older turns are folded into the running summary (LLM)
Results: results/phase2/<NAME>.json (turns, recalled/saved memories, compaction events, tokens, process id) and
results/phase2/<NAME>.jsonl (trajectory events). The Day 14 mock IT backend and guarded executor provide the tools;
write tools need approval, which no one gives in these runs (approval_missing).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import textwrap
from datetime import UTC, datetime

from lab_it_helpdesk.approval import ScriptedApprover
from lab_it_helpdesk.backend import MockITBackend
from lab_it_helpdesk.executor import GuardedExecutor, Session
from lab_it_helpdesk.models import GroqModel
from lab_it_helpdesk.trajectory import TrajectoryLogger

from common.config import LLM_MODEL, RESULTS, require_groq_key

from .long_term import LongTermMemory
from .memory_agent import LocalToolBackend, MemoryAgent
from .short_term import ShortTermMemory
from .summarizer import LLMSummarizer


def wrap(text: str, indent: str = "      ") -> str:
    return textwrap.fill(text, 140, initial_indent=indent, subsequent_indent=indent)


async def run(args) -> dict:
    require_groq_key()
    out_dir = RESULTS / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = TrajectoryLogger(args.name, out_dir / f"{args.name}.jsonl")
    executor = GuardedExecutor(MockITBackend(), Session(args.user), ScriptedApprover([]), log)
    summarizer = LLMSummarizer()
    stm = ShortTermMemory(summarizer=summarizer, max_turns=args.max_turns, max_tokens=args.max_tokens)
    ltm = LongTermMemory(args.store) if args.store else None
    agent = MemoryAgent(GroqModel(LLM_MODEL, 0.0), LocalToolBackend(executor), args.user, stm, ltm, log=log)
    print(
        f"== session '{args.name}' | process id {os.getpid()} | user {args.user} | short-term: last {args.max_turns} turns "
        f"+ running summary | long-term: {'ChromaDB ' + str(args.store) if ltm else 'off'}"
        + (f" ({ltm.count(args.user)} stored facts at start)" if ltm else "")
    )
    turns = []
    for i, msg in enumerate(args.messages, 1):
        r = await agent.chat(msg)
        turns.append(r.__dict__)
        print(f"-- turn {i}: USER: {msg}")
        for m in r.recalled:
            print(f"   recalled from long-term memory: {m['fact']!r} (similarity {m['similarity']})")
        for c in r.tool_calls:
            print(f"   tool call: {c['tool']} {c['arguments']} -> {c['status']}")
        for f in r.saved_memories:
            print(f"   saved to long-term memory: {f!r}")
        print(
            f"   ASSISTANT ({r.outcome}, {r.usage['model_calls']} model calls, "
            f"{r.usage['prompt_tokens']}+{r.usage['completion_tokens']} tokens):"
        )
        print(wrap(r.answer))
        if r.compaction:
            c = r.compaction
            print(
                f"   COMPACTION ({c['reason']}): folded {c['folded_turns']} turn(s); history {c['history_tokens_before']} -> "
                f"{c['history_tokens_after']} tokens; summary now {c['summary_tokens']} tokens:"
            )
            print(wrap(c["summary"]))
    totals = {k: sum(t["usage"][k] for t in turns) for k in ("model_calls", "prompt_tokens", "completion_tokens")}
    result = {
        "name": args.name,
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "user": args.user,
        "model": LLM_MODEL,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "store": str(args.store) if ltm else None,
        "turns": turns,
        "final_summary": stm.summary,
        "compactions": [e.__dict__ for e in stm.events],
        "agent_usage": totals,
        "summarizer_usage": summarizer.usage,
        "stored_facts_at_end": ltm.count(args.user) if ltm else None,
    }
    (out_dir / f"{args.name}.json").write_text(json.dumps(result, indent=2, default=str))
    print(
        f"== totals: agent {totals['model_calls']} calls, {totals['prompt_tokens']}+{totals['completion_tokens']} tokens; "
        f"summarizer {summarizer.usage['calls']} calls, "
        f"{summarizer.usage['prompt_tokens']}+{summarizer.usage['completion_tokens']} tokens"
        f" | saved results/phase2/{args.name}.json"
    )
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--user", default="jsmith")
    ap.add_argument("--store", default=None)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("messages", nargs="+")
    asyncio.run(run(ap.parse_args(argv)))


if __name__ == "__main__":
    main()
