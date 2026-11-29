"""Analyse a benchmark run: per-configuration metrics, baseline vs optimized comparison, cache breakdown.

    python -m perf.analyze results/perf/benchmark-1        # writes summary.json and comparison.md in that folder

Everything is computed from requests.jsonl (the saved per-request records); nothing is re-run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .stats import summary


def _pct(new, old):
    return None if not old else round((new - old) / old * 100, 1)


def config_metrics(rs: list[dict]) -> dict:
    n = len(rs)
    cost = sum(r["usage"]["cost_usd"] for r in rs)
    return {
        "requests": n,
        "successful": sum(r["status"] == "success" for r in rs),
        "failed": sum(r["status"] != "success" for r in rs),
        "success_rate": round(sum(r["status"] == "success" for r in rs) / n, 4) if n else None,
        "correct": sum(bool(r["correct"]) for r in rs),
        "correctness_rate": round(sum(bool(r["correct"]) for r in rs) / n, 4) if n else None,
        "model_calls": sum(r["usage"]["model_calls"] for r in rs),
        "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in rs),
        "completion_tokens": sum(r["usage"]["completion_tokens"] for r in rs),
        "reasoning_tokens": sum(r["usage"]["reasoning_tokens"] for r in rs),
        "cached_prompt_tokens": sum(r["usage"]["cached_tokens"] for r in rs),
        "total_tokens": sum(r["usage"]["total_tokens"] for r in rs),
        "tokens_per_task": round(sum(r["usage"]["total_tokens"] for r in rs) / n, 1) if n else None,
        "cost_usd_total": round(cost, 8),
        "cost_per_task_usd": round(cost / n, 8) if n else None,
        "response_cache_hits": sum(bool(r["response_cache_hit"]) for r in rs),
        "response_cache_hit_rate": round(sum(bool(r["response_cache_hit"]) for r in rs) / n, 4) if n else None,
        "latency_ms": summary(r["latency_ms"] for r in rs),
        "tool_calls": sum(len(r["tool_calls"]) for r in rs),
        "tool_calls_by_status": _count(f"{c['tool']}:{c['status']}" for r in rs for c in r["tool_calls"]),
    }


def _count(xs) -> dict:
    out: dict[str, int] = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items()))


def compare(base: dict, opt: dict) -> dict:
    return {
        "cost_per_task_change_pct": _pct(opt["cost_per_task_usd"], base["cost_per_task_usd"]),
        "total_cost_change_pct": _pct(opt["cost_usd_total"], base["cost_usd_total"]),
        "tokens_per_task_change_pct": _pct(opt["tokens_per_task"], base["tokens_per_task"]),
        "prompt_tokens_change_pct": _pct(opt["prompt_tokens"], base["prompt_tokens"]),
        "completion_tokens_change_pct": _pct(opt["completion_tokens"], base["completion_tokens"]),
        "model_calls_change_pct": _pct(opt["model_calls"], base["model_calls"]),
        "p50_latency_change_pct": _pct(opt["latency_ms"]["p50"], base["latency_ms"]["p50"]),
        "p95_latency_change_pct": _pct(opt["latency_ms"]["p95"], base["latency_ms"]["p95"]),
        "mean_latency_change_pct": _pct(opt["latency_ms"]["mean"], base["latency_ms"]["mean"]),
        "correctness_change_points": round((opt["correctness_rate"] - base["correctness_rate"]) * 100, 1),
        "success_rate_change_points": round((opt["success_rate"] - base["success_rate"]) * 100, 1),
    }


def analyse(run_dir: Path) -> dict:
    recs = [json.loads(line) for line in (run_dir / "requests.jsonl").read_text().splitlines()]
    by = {c: [r for r in recs if r["config"] == c] for c in ("baseline", "optimized")}
    paired = sorted({r["item_id"] for r in by["baseline"]} & {r["item_id"] for r in by["optimized"]})
    by = {c: [r for r in rs if r["item_id"] in paired] for c, rs in by.items()}
    m = {c: config_metrics(rs) for c, rs in by.items()}
    hit_ids = {r["item_id"] for r in by["optimized"] if r["response_cache_hit"]}
    miss = {c: config_metrics([r for r in rs if r["item_id"] not in hit_ids]) for c, rs in by.items()}
    hits = {c: config_metrics([r for r in rs if r["item_id"] in hit_ids]) for c, rs in by.items()} if hit_ids else None
    out = {
        "run": run_dir.name,
        "paired_items": len(paired),
        "metrics": m,
        "comparison": compare(m["baseline"], m["optimized"]),
        "breakdown": {
            "optimized_cache_hit_items": sorted(hit_ids),
            "cache_miss_items": {"metrics": miss, "comparison": compare(miss["baseline"], miss["optimized"])},
            "cache_hit_items": None
            if hits is None
            else {"metrics": hits, "comparison": compare(hits["baseline"], hits["optimized"])},
        },
        "per_item": [
            {
                "item_id": i,
                **{
                    f"{c}_{k}": next(r for r in by[c] if r["item_id"] == i)[f]
                    for c in ("baseline", "optimized")
                    for k, f in (("ms", "latency_ms"), ("correct", "correct"), ("cache_hit", "response_cache_hit"))
                },
                "baseline_tokens": next(r for r in by["baseline"] if r["item_id"] == i)["usage"]["total_tokens"],
                "optimized_tokens": next(r for r in by["optimized"] if r["item_id"] == i)["usage"]["total_tokens"],
                "baseline_cost": next(r for r in by["baseline"] if r["item_id"] == i)["usage"]["cost_usd"],
                "optimized_cost": next(r for r in by["optimized"] if r["item_id"] == i)["usage"]["cost_usd"],
            }
            for i in paired
        ],
    }
    return out


def markdown(a: dict) -> str:
    b, o, c = a["metrics"]["baseline"], a["metrics"]["optimized"], a["comparison"]
    rows = [
        ("Requests", b["requests"], o["requests"], ""),
        ("Success rate", b["success_rate"], o["success_rate"], f"{c['success_rate_change_points']:+} pts"),
        (
            "Correct answers",
            f"{b['correct']}/{b['requests']}",
            f"{o['correct']}/{o['requests']}",
            f"{c['correctness_change_points']:+} pts",
        ),
        ("Model calls", b["model_calls"], o["model_calls"], f"{c['model_calls_change_pct']:+}%"),
        ("Prompt tokens", b["prompt_tokens"], o["prompt_tokens"], f"{c['prompt_tokens_change_pct']:+}%"),
        (
            "Completion tokens (incl. reasoning)",
            b["completion_tokens"],
            o["completion_tokens"],
            f"{c['completion_tokens_change_pct']:+}%",
        ),
        ("Tokens per task", b["tokens_per_task"], o["tokens_per_task"], f"{c['tokens_per_task_change_pct']:+}%"),
        (
            "Cost per task (USD)",
            f"{b['cost_per_task_usd']:.6f}",
            f"{o['cost_per_task_usd']:.6f}",
            f"{c['cost_per_task_change_pct']:+}%",
        ),
        ("Total cost (USD)", f"{b['cost_usd_total']:.6f}", f"{o['cost_usd_total']:.6f}", f"{c['total_cost_change_pct']:+}%"),
        ("Latency p50 (ms)", b["latency_ms"]["p50"], o["latency_ms"]["p50"], f"{c['p50_latency_change_pct']:+}%"),
        ("Latency p95 (ms)", b["latency_ms"]["p95"], o["latency_ms"]["p95"], f"{c['p95_latency_change_pct']:+}%"),
        ("Latency mean (ms)", b["latency_ms"]["mean"], o["latency_ms"]["mean"], f"{c['mean_latency_change_pct']:+}%"),
        ("Response-cache hit rate", b["response_cache_hit_rate"], o["response_cache_hit_rate"], ""),
    ]
    lines = [
        f"# Benchmark {a['run']}: baseline vs optimized ({a['paired_items']} paired requests)",
        "",
        "| Metric | Baseline | Optimized | Change |",
        "|---|---|---|---|",
    ]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |" for r in rows]
    mb, mo, mc = (
        a["breakdown"]["cache_miss_items"]["metrics"]["baseline"],
        a["breakdown"]["cache_miss_items"]["metrics"]["optimized"],
        a["breakdown"]["cache_miss_items"]["comparison"],
    )
    lines += [
        "",
        f"## Requests the optimized agent did NOT answer from cache ({mb['requests']}): effect of reasoning_effort=low + compact tool output",
        "",
        "| Metric | Baseline | Optimized | Change |",
        "|---|---|---|---|",
        f"| Cost per task (USD) | {mb['cost_per_task_usd']:.6f} | {mo['cost_per_task_usd']:.6f} | {mc['cost_per_task_change_pct']:+}% |",
        f"| Prompt tokens | {mb['prompt_tokens']} | {mo['prompt_tokens']} | {mc['prompt_tokens_change_pct']:+}% |",
        f"| Completion tokens | {mb['completion_tokens']} | {mo['completion_tokens']} | {mc['completion_tokens_change_pct']:+}% |",
        f"| Latency p50 (ms) | {mb['latency_ms']['p50']} | {mo['latency_ms']['p50']} | {mc['p50_latency_change_pct']:+}% |",
        f"| Latency p95 (ms) | {mb['latency_ms']['p95']} | {mo['latency_ms']['p95']} | {mc['p95_latency_change_pct']:+}% |",
        f"| Correct | {mb['correct']}/{mb['requests']} | {mo['correct']}/{mo['requests']} | {mc['correctness_change_points']:+} pts |",
    ]
    if a["breakdown"]["cache_hit_items"]:
        hb, ho = (
            a["breakdown"]["cache_hit_items"]["metrics"]["baseline"],
            a["breakdown"]["cache_hit_items"]["metrics"]["optimized"],
        )
        lines += [
            "",
            f"## Requests answered from the response cache ({ho['requests']}): {', '.join(a['breakdown']['optimized_cache_hit_items'])}",
            "",
            f"Baseline mean latency {hb['latency_ms']['mean']} ms and ${hb['cost_per_task_usd']:.6f} per task; optimized "
            f"{ho['latency_ms']['mean']} ms and ${ho['cost_per_task_usd']:.6f} per task (no model call). Correct: "
            f"{hb['correct']}/{hb['requests']} vs {ho['correct']}/{ho['requests']}.",
        ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    run_dir = Path((argv or sys.argv[1:])[0])
    a = analyse(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(a, indent=2))
    (run_dir / "comparison.md").write_text(markdown(a))
    print(markdown(a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
