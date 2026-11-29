"""Ask the traced helpdesk agent one or more questions (real model, MCP server in a separate process).

    DAY17_ENV_FILE=../../../Day-14/01-Code/day14-agent-development/.env \
    HELPDESK_OTLP_ENDPOINT=localhost:4317 \
    python -m helpdesk_agent.ask --config optimized "How many days of annual leave do I get?"

Prints the answer, the tool calls, tokens, estimated cost, latency and the trace id to look up in Phoenix
(http://localhost:6006, project "day17-helpdesk-agent"). With --out, the request records are saved as JSON.
Use development questions here, never the evaluation scenarios.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from . import telemetry as tm
from .agent import ResponseCache
from .config import CONFIGS, RESULTS, require_groq_key
from .runtime import connected_agent, make_model, subprocess_server


async def run(args) -> list[dict]:
    config = CONFIGS[args.config]
    out_dir = Path(args.out).parent if args.out else RESULTS / "demo"
    model = make_model(config)
    cache = ResponseCache()
    holder: dict = {}
    records = []
    with subprocess_server(out_dir / "ask-server-audit.jsonl", args.spans, out_dir / "ask-server.log") as handle:
        async with connected_agent(
            handle, config, model, token_kind=args.token, approvals=args.approve, response_cache=cache, backend_holder=holder
        ) as agent:
            for i, q in enumerate(args.questions, 1):
                rec = await agent.ask(q, request_id=f"ask-{i}")
                records.append(rec)
                u = rec["usage"]
                print(f"\n[{i}] {q}")
                print(f"    answer      : {rec['answer']}")
                print(f"    tool calls  : {', '.join(f'{c["tool"]}={c["status"]}' for c in rec['tool_calls']) or '-'}")
                print(
                    f"    model calls : {u['model_calls']}   tokens in/out/total: {u['prompt_tokens']}/{u['completion_tokens']}/"
                    f"{u['total_tokens']} (cached {u['cached_tokens']})   est. cost: ${u['cost_usd']:.6f}"
                )
                print(
                    f"    latency     : {rec['latency_ms']:.0f} ms   status: {rec['status']}   response cache hit: "
                    f"{rec['response_cache_hit']}"
                )
                print(f"    trace id    : {rec['trace_id']}   config: {config.name}")
    tm.flush()
    return records


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", nargs="+")
    ap.add_argument("--config", choices=sorted(CONFIGS), default="optimized")
    ap.add_argument("--token", choices=["agent", "readonly", "akumar"], default="agent")
    ap.add_argument("--approve", nargs="*", default=[], choices=["approved", "denied", "no_response"])
    ap.add_argument("--out", type=Path, help="save request records (JSON)")
    ap.add_argument("--spans", type=Path, help="also save all spans (agent + server) to this JSONL")
    args = ap.parse_args(argv)
    require_groq_key()
    tm.setup_tracing("helpdesk-agent", jsonl_path=args.spans)
    records = asyncio.run(run(args))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": CONFIGS[args.config].as_dict(), "records": records}, indent=2))
        print(f"\nsaved {args.out}")
    if os.getenv("HELPDESK_OTLP_ENDPOINT"):
        print("traces exported to Phoenix: http://localhost:6006  (project day17-helpdesk-agent)")


if __name__ == "__main__":
    main()
