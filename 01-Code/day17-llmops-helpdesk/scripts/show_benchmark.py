"""Show saved benchmark records for one configuration (no model call).

python scripts/show_benchmark.py results/perf/benchmark-2 baseline|optimized
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]

from perf.stats import summary  # noqa: E402

run, config = Path(sys.argv[1]), sys.argv[2]
rows = sorted((json.loads(x) for x in (run / "requests.jsonl").read_text().splitlines()), key=lambda r: r["index"])
rows = [r for r in rows if r["config"] == config]
print(f"{run.name} · {config} · {len(rows)} requests (saved records, no model call)\n")
print(
    f"{'item':6} {'kind':6} {'latency':>9} {'calls':>5} {'prompt':>7} {'compl':>6} {'cached':>6} {'cost USD':>10}  cache  correct  tools"
)
for r in rows:
    u = r["usage"]
    tools = ",".join(f"{c['tool']}:{c['status']}" for c in r["tool_calls"]) or "-"
    print(
        f"{r['item_id']:6} {r['kind']:6} {r['latency_ms']:7.0f}ms {u['model_calls']:5} {u['prompt_tokens']:7} {u['completion_tokens']:6} "
        f"{u['cached_tokens']:6} {u['cost_usd']:10.6f}  {'HIT ' if r['response_cache_hit'] else 'miss'}   {str(r['correct']):5}    {tools}"
    )
lat = summary(r["latency_ms"] for r in rows)
cost = sum(r["usage"]["cost_usd"] for r in rows)
print(
    f"\nsuccess {sum(r['status'] == 'success' for r in rows)}/{len(rows)} · correct {sum(r['correct'] for r in rows)}/{len(rows)} · "
    f"tokens {sum(r['usage']['total_tokens'] for r in rows):,} · cost ${cost:.6f} (${cost / len(rows):.6f}/task) · "
    f"latency p50 {lat['p50']:.0f} ms, p95 {lat['p95']:.0f} ms, mean {lat['mean']:.0f} ms"
)
