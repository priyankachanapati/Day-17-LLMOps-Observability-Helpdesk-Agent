"""Cost and latency benchmark: baseline vs optimized agent on the same 30-request workload (real model).

    DAY17_ENV_FILE=... HELPDESK_OTLP_ENDPOINT=localhost:4317 python -m perf.benchmark --out results/perf/benchmark-1 [--resume]

Method
  * one MCP server in a separate process (distributed traces: agent + server spans in Phoenix)
  * two agents, each with its own MCP session, model client and caches: `baseline` (= Day 15 agent: provider-default
    reasoning effort, full search_kb output, no caches) and `optimized` (reasoning_effort=low, compact search_kb
    output, KB-result cache, response cache)
  * requests are INTERLEAVED (item i: both configs back to back) and the order alternates (even i: baseline first,
    odd i: optimized first), so API-latency drift over time affects both configurations equally
  * every request is timed end to end (agent.ask wall clock), tokens come from the API's usage fields, cost from the
    documented list price (helpdesk_agent/pricing.py); correctness = the workload's regex check on the answer
Rate limits (free tier: 8,000 tokens per minute): hidden SDK retries are DISABLED (max_retries=0) so no back-off wait is
ever inside a measured latency. Before each request the runner waits, OUTSIDE the timed section, until the per-minute
budget from Groq's x-ratelimit headers covers a request (pacing). If a request is still throttled (HTTP 429), that
attempt is discarded (logged in throttled-attempts.jsonl with its partial tokens) and the request is repeated after a
pause; the recorded measurement is always an unthrottled execution. (benchmark-1 ran without this and was aborted.)
Outputs: requests.jsonl (one record per request and config), spans.jsonl (agent spans), server-spans.jsonl, run-meta.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from evals.checks import normalise_text
from helpdesk_agent import telemetry as tm
from helpdesk_agent.agent import ResponseCache
from helpdesk_agent.config import BASELINE, DATA, OPTIMIZED, PROJECT_ROOT, require_groq_key
from helpdesk_agent.models import RATE_LIMIT
from helpdesk_agent.runtime import connected_agent, make_model, subprocess_server

WORKLOAD = DATA / "perf_workload.json"
RATE_LIMIT_MARKERS = ("RateLimitError", "rate_limit", "Rate limit", "429")
TOKENS_NEEDED = 4500  # headroom for one request (largest baseline request seen in the pilot runs: ~3.6k tokens)
MAX_THROTTLED_ATTEMPTS = 6


async def pace(log) -> float:
    """Wait (outside any timed section) until the per-minute token budget covers one request. Returns seconds waited."""
    rem, reset, updated = RATE_LIMIT["remaining_tokens"], RATE_LIMIT["reset_tokens_s"], RATE_LIMIT["updated"]
    if rem is None or rem >= TOKENS_NEEDED:
        return 0.0
    wait = max(0.0, reset - (time.time() - updated)) + 0.5
    log(f"   pacing: {rem} tokens left this minute, waiting {wait:.1f}s (not part of any measurement)")
    await asyncio.sleep(wait)
    RATE_LIMIT["remaining_tokens"] = None  # refilled; the next response header updates it
    return wait


def correct(item: dict, answer: str) -> bool:
    text = normalise_text(answer)
    return all(re.search(p, text, re.I) for p in item["expect"])


async def run(args) -> int:
    items = json.loads(WORKLOAD.read_text())["requests"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    req_path = out / "requests.jsonl"
    done = set()
    if req_path.exists():
        if not args.resume:
            print(f"{req_path} exists: use --resume or a new --out (official runs are never overwritten)", file=sys.stderr)
            return 2
        done = {(r["item_id"], r["config"]) for r in map(json.loads, req_path.read_text().splitlines())}
    meta = out / "run-meta.json"
    if not meta.exists():
        meta.write_text(
            json.dumps(
                {
                    "started_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "workload": str(WORKLOAD.relative_to(PROJECT_ROOT)),
                    "configs": {"baseline": BASELINE.as_dict(), "optimized": OPTIMIZED.as_dict()},
                    "order": "interleaved per item; even index baseline first, odd index optimized first",
                },
                indent=2,
            )
        )
    if done:
        print(f"resuming: {len(done)} records already saved; the response cache is rebuilt from them")
        m = json.loads(meta.read_text())
        m.setdefault("resumes", []).append({"utc": datetime.now(UTC).isoformat(timespec="seconds"), "records_before": len(done)})
        meta.write_text(json.dumps(m, indent=2))
    tm.setup_tracing("helpdesk-agent-benchmark", jsonl_path=out / "spans.jsonl")
    stopped = False
    with subprocess_server(out / "server-audit.jsonl", out / "server-spans.jsonl", out / "server.log") as handle:
        caches = {"baseline": ResponseCache(), "optimized": ResponseCache()}
        holders: dict[str, dict] = {"baseline": {}, "optimized": {}}
        models = {"baseline": make_model(BASELINE, max_retries=0), "optimized": make_model(OPTIMIZED, max_retries=0)}
        async with (
            connected_agent(
                handle, BASELINE, models["baseline"], response_cache=caches["baseline"], backend_holder=holders["baseline"]
            ) as a_base,
            connected_agent(
                handle, OPTIMIZED, models["optimized"], response_cache=caches["optimized"], backend_holder=holders["optimized"]
            ) as a_opt,
        ):
            agents = {"baseline": a_base, "optimized": a_opt}
            if done:  # a resumed run continues with the cache state an uninterrupted run would have had
                from helpdesk_agent.agent import cacheable_record

                for r in map(json.loads, req_path.read_text().splitlines()):
                    agent = agents[r["config"]]
                    if agent.response_cache is not None and cacheable_record(r):
                        agent.response_cache.put(agent._key(r["request"]), r["answer"], r["trace_id"])
            for i, item in enumerate(items):
                order = ["baseline", "optimized"] if i % 2 == 0 else ["optimized", "baseline"]
                for name in order:
                    if (item["id"], name) in done:
                        continue
                    waited, throttled = 0.0, 0
                    while True:
                        waited += await pace(print)
                        rec = await agents[name].ask(item["request"], request_id=f"{item['id']}:{name}")
                        if not (rec["outcome"] == "model_error" and any(m in rec["answer"] for m in RATE_LIMIT_MARKERS)):
                            break
                        throttled += 1
                        with (out / "throttled-attempts.jsonl").open("a") as f:
                            f.write(
                                json.dumps(
                                    {
                                        "item_id": item["id"],
                                        "config": name,
                                        "attempt": throttled,
                                        "trace_id": rec["trace_id"],
                                        "partial_usage": rec["usage"],
                                        "error": rec["answer"][:300],
                                        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
                                    }
                                )
                                + "\n"
                            )
                        daily = "per day" in rec["answer"] or "TPD" in rec["answer"]
                        if daily or throttled >= MAX_THROTTLED_ATTEMPTS:
                            print(
                                f"{item['id']} {name}: {'daily quota' if daily else 'repeated throttling'} - stopping; "
                                "rerun with --resume later",
                                file=sys.stderr,
                            )
                            stopped = True
                            break
                        print(f"   {item['id']} {name}: throttled (429) - attempt discarded, retrying after 20s")
                        await asyncio.sleep(20)
                        RATE_LIMIT["remaining_tokens"] = None
                    if stopped:
                        break
                    backend = holders[name]["backend"]
                    rec |= {
                        "item_id": item["id"],
                        "index": i,
                        "kind": item["kind"],
                        "repeat_of": item.get("repeat_of"),
                        "order_position": order.index(name),
                        "pacing_wait_s": round(waited, 1),
                        "throttled_attempts_discarded": throttled,
                        "sdk_max_retries": 0,
                        "correct": correct(item, rec["answer"]),
                        "kb_cache_hits_total": backend.stats["kb_cache_hits"],
                        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    }
                    with req_path.open("a") as f:
                        f.write(json.dumps(rec, default=str) + "\n")
                    u = rec["usage"]
                    print(
                        f"{item['id']:6} {name:9} {rec['latency_ms']:7.0f} ms  tokens {u['total_tokens']:5}  ${u['cost_usd']:.6f}  "
                        f"cache={'HIT ' if rec['response_cache_hit'] else 'miss'} correct={rec['correct']} {rec['status']}"
                    )
                if stopped:
                    break
    tm.flush()
    return 3 if stopped else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "perf" / "benchmark-1"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    require_groq_key()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
