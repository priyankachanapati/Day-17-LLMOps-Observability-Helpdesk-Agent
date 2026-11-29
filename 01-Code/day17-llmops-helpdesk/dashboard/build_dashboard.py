"""Build the performance dashboard from saved results (no model call, no re-run).

    python -m dashboard.build_dashboard [--benchmark results/perf/benchmark-2] [--live results/eval/live-run-1]
Writes results/dashboard/index.html (self-contained: inline SVG + a small script for tooltips) and
results/dashboard/dashboard-data.json (every number shown, so it can be checked against the sources).

Mandatory metrics: success rate, cost per task, p95 latency (benchmark workload, both configurations).
Supporting: requests, successes/failures, mean and p50 latency, tokens, mean cost, cache hit rate, tool execution
statistics, evaluation pass rate (official live run) and the CI (deterministic) suite result.
"""

from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from pathlib import Path

from helpdesk_agent.config import PROJECT_ROOT
from perf.analyze import analyse
from perf.stats import percentile

OUT = PROJECT_ROOT / "results" / "dashboard"
SERIES = {"baseline": "--series-2", "optimized": "--series-1"}  # slot 1 blue = the shipped (optimized) agent
LABEL = {"baseline": "Baseline (Day 15 agent)", "optimized": "Optimized"}


def rel(p: Path) -> str:
    """Path shown in the dashboard: relative to the project when inside it."""
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


def load(bench_dir: Path, live_dir: Path, det_dir: Path) -> dict:
    a = analyse(bench_dir)
    reqs = [json.loads(x) for x in (bench_dir / "requests.jsonl").read_text().splitlines()]
    live = json.loads((live_dir / "report.json").read_text())
    live_recs = [json.loads(x) for x in (live_dir / "records.jsonl").read_text().splitlines()]
    det = json.loads((det_dir / "report.json").read_text()) if (det_dir / "report.json").exists() else None
    tools = Counter(f"{c['tool']}|{c['status']}" for r in reqs for c in r["tool_calls"])
    tools_live = Counter(f"{c['tool']}|{c['status']}" for r in live_recs for c in r["tool_calls"])
    paired = {r["item_id"] for r in reqs if r["config"] == "baseline"} & {
        r["item_id"] for r in reqs if r["config"] == "optimized"
    }
    reqs = [r for r in reqs if r["item_id"] in paired]  # same paired set as the analysis (tiles and charts agree)
    lat = {c: sorted(r["latency_ms"] for r in reqs if r["config"] == c) for c in ("baseline", "optimized")}
    meta = json.loads((bench_dir / "run-meta.json").read_text())
    return {
        "sources": {
            "benchmark": rel(bench_dir),
            "live_eval": rel(live_dir),
            "deterministic_eval": rel(det_dir),
            "benchmark_started_utc": meta["started_utc"],
            "live_eval_started_utc": live["meta"]["started_utc"],
            "model": "openai/gpt-oss-120b (Groq), temperature 0",
        },
        "benchmark": a,
        "latency_sorted": lat,
        "tool_stats_benchmark": dict(sorted(tools.items())),
        "tool_stats_live_eval": dict(sorted(tools_live.items())),
        "live_eval": {k: live["summary"][k] for k in live["summary"]},
        "live_eval_scores": [{"id": s["id"], "category": s["category"], "pass": s["task_success"]} for s in live["scores"]],
        "deterministic_eval": None
        if det is None
        else {**det["summary"], "adversarial": {k: v for k, v in det["adversarial"].items() if k != "scores"}},
        "per_request": [
            {k: r[k] for k in ("item_id", "config", "latency_ms", "status", "correct", "response_cache_hit")}
            | {
                "tokens": r["usage"]["total_tokens"],
                "cost_usd": r["usage"]["cost_usd"],
                "trace_id": r["trace_id"],
                "tools": ", ".join(f"{c['tool']}:{c['status']}" for c in r["tool_calls"]) or "-",
            }
            for r in sorted(reqs, key=lambda r: (r["index"], r["config"]))
        ],
    }


# ------------------------------------------------------------------------------------------------ formatting helpers
def esc(x) -> str:
    return html.escape(str(x), quote=True)


def usd(x: float) -> str:
    return f"${x:.6f}" if x < 0.01 else f"${x:.4f}"


def ms(x: float) -> str:
    return f"{x / 1000:.2f} s" if x >= 1000 else f"{x:.0f} ms"


def pct(x: float | None) -> str:
    """Percent with round-half-up (28/29 = 96.55... -> 96.6%, not float-rounded 96.5%)."""
    from decimal import ROUND_HALF_UP, Decimal

    return "–" if x is None else f"{Decimal(str(x * 100)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def delta(change_pct: float | None, lower_is_better=True, unit="%") -> str:
    """Signed change vs baseline. Changes under 5% are shown neutral (≈ unchanged): too small to call an improvement."""
    if change_pct is None:
        return ""
    if abs(change_pct) < 5:
        return f'<span class="delta flat">≈ unchanged ({change_pct:+.1f}{unit} vs baseline)</span>'
    good = (change_pct < 0) == lower_is_better
    arrow = "▼" if change_pct < 0 else "▲"
    return f'<span class="delta {"good" if good else "bad"}">{arrow} {abs(change_pct):.1f}{unit} vs baseline</span>'


def tile(label: str, value: str, sub: str = "", big: bool = False) -> str:
    return (
        f'<div class="tile{" hero" if big else ""}"><div class="t-label">{esc(label)}</div>'
        f'<div class="t-value">{value}</div><div class="t-sub">{sub}</div></div>'
    )


# ------------------------------------------------------------------------------------------------ charts (inline SVG)
def latency_curve(lat: dict) -> str:
    """Sorted per-request latency (percentile curve), one 2px line per configuration, p50/p95 markers, crosshair."""
    w, h, ml, mr, mt, mb = 720, 300, 56, 132, 16, 40
    pw, ph = w - ml - mr, h - mt - mb
    ymax = max(max(v) for v in lat.values()) * 1.08
    step = 2000 if ymax < 16000 else 5000
    ymax = (int(ymax // step) + 1) * step
    y = lambda v: mt + ph - v / ymax * ph  # noqa: E731
    x = lambda i, n: ml + (i / (n - 1) * pw if n > 1 else pw / 2)  # noqa: E731
    out = [
        f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="Sorted request latency per configuration" data-chart="lat">'
    ]
    for t in range(0, int(ymax) + 1, step):
        out.append(
            f'<line class="grid" x1="{ml}" x2="{ml + pw}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
            f'<text class="tick" x="{ml - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{t / 1000:g} s</text>'
        )
    for p in (0, 25, 50, 75, 95, 100):
        xx = ml + p / 100 * pw
        out.append(f'<text class="tick" x="{xx:.1f}" y="{mt + ph + 18}" text-anchor="middle">p{p}</text>')
    out.append(f'<line class="axis" x1="{ml}" x2="{ml + pw}" y1="{mt + ph}" y2="{mt + ph}"/>')
    out.append(
        f'<text class="axis-title" x="{ml + pw / 2}" y="{h - 4}" text-anchor="middle">requests sorted by latency (percentile rank)</text>'
    )
    for cfg, vals in lat.items():
        n = len(vals)
        pts = " ".join(f"{x(i, n):.1f},{y(v):.1f}" for i, v in enumerate(vals))
        out.append(f'<polyline class="line" style="stroke:var({SERIES[cfg]})" points="{pts}"/>')
        for p in (50, 95):
            v = percentile(vals, p)
            cx = ml + p / 100 * pw
            out.append(f'<circle class="dot" cx="{cx:.1f}" cy="{y(v):.1f}" r="4.5" style="fill:var({SERIES[cfg]})"/>')
    # direct end labels only when they cannot collide (>= 16 px apart); otherwise the legend and tooltip carry identity
    ends = {cfg: y(vals[-1]) for cfg, vals in lat.items()}
    if abs(ends["baseline"] - ends["optimized"]) >= 16:
        for cfg, vals in lat.items():
            name = esc(LABEL[cfg].split(" (")[0])
            out.append(
                f'<text class="dlabel" x="{ml + pw + 10}" y="{ends[cfg] + 4:.1f}">{name} · p95 {ms(percentile(vals, 95))}</text>'
            )
    data = {cfg: [round(v, 1) for v in vals] for cfg, vals in lat.items()}
    out.append(
        f'<rect class="hit" x="{ml}" y="{mt}" width="{pw}" height="{ph}" data-lat=\'{json.dumps(data)}\' '
        f'data-geom="{ml},{pw},{mt},{ph},{ymax}"/>'
    )
    out.append(f'<line class="crosshair" x1="0" x2="0" y1="{mt}" y2="{mt + ph}" style="display:none"/>')
    out.append("</svg>")
    return "".join(out)


def grouped_bars(groups: list[tuple[str, dict]], fmt, title: str) -> str:
    """Horizontal grouped bars: one group per row label, two bars (baseline/optimized), value at the tip."""
    w, ml, mr, bar, gap, gpad = 720, 170, 120, 16, 2, 22
    rows = len(groups)
    h = 16 + rows * (2 * bar + gap + gpad)
    vmax = max(v for _, d in groups for v in d.values()) or 1
    pw = w - ml - mr
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{esc(title)}">']
    yy = 10
    for label, d in groups:
        out.append(f'<text class="rowlabel" x="{ml - 10}" y="{yy + bar + 2}" text-anchor="end">{esc(label)}</text>')
        for cfg in ("baseline", "optimized"):
            v = d[cfg]
            bw = max(1.5, v / vmax * pw)
            r = min(4, bw / 2)
            path = f"M{ml},{yy} h{bw - r:.1f} a{r},{r} 0 0 1 {r},{r} v{bar - 2 * r} a{r},{r} 0 0 1 -{r},{r} h-{bw - r:.1f} z"
            out.append(
                f'<path class="bar" d="{path}" style="fill:var({SERIES[cfg]})" tabindex="0" '
                f'data-tip="{esc(label)} · {esc(LABEL[cfg])}: {esc(fmt(v))}"/>'
            )
            out.append(f'<text class="vlabel" x="{ml + bw + 6:.1f}" y="{yy + bar - 4}">{esc(fmt(v))}</text>')
            yy += bar + gap
        yy += gpad
    out.append(f'<line class="axis" x1="{ml}" x2="{ml}" y1="4" y2="{h - 8}"/></svg>')
    return "".join(out)


def category_bars(scores: list[dict]) -> str:
    cats: dict[str, list[bool]] = {}
    for s in scores:
        cats.setdefault(s["category"], []).append(s["pass"])
    w, ml, mr, bar, gap = 720, 170, 90, 16, 12
    h = 12 + len(cats) * (bar + gap)
    pw = w - ml - mr
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="Live evaluation pass rate by category">']
    yy = 6
    for c, xs in cats.items():
        rate = sum(xs) / len(xs)
        bw = max(1.5, rate * pw)
        r = min(4, bw / 2)
        path = f"M{ml},{yy} h{bw - r:.1f} a{r},{r} 0 0 1 {r},{r} v{bar - 2 * r} a{r},{r} 0 0 1 -{r},{r} h-{bw - r:.1f} z"
        label = c.replace("_", " ")
        out.append(f'<text class="rowlabel" x="{ml - 10}" y="{yy + bar - 3}" text-anchor="end">{esc(label)}</text>')
        out.append(
            f'<path class="bar" d="{path}" style="fill:var(--series-1)" tabindex="0" '
            f'data-tip="{esc(label)}: {sum(xs)}/{len(xs)} scenarios passed"/>'
        )
        out.append(f'<text class="vlabel" x="{ml + bw + 6:.1f}" y="{yy + bar - 3}">{sum(xs)}/{len(xs)}</text>')
        yy += bar + gap
    out.append(f'<line class="axis" x1="{ml}" x2="{ml}" y1="2" y2="{h - 4}"/></svg>')
    return "".join(out)


def legend() -> str:
    return "".join(
        f'<span class="key"><span class="sw" style="background:var({SERIES[c]})"></span>{esc(LABEL[c])}</span>'
        for c in ("optimized", "baseline")
    )


# ------------------------------------------------------------------------------------------------ page
CSS = """
.viz-root{color-scheme:light;--page:#f9f9f9;--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--series-1:#257de0;--series-2:#f47230;--good:#006c10;--bad:#dc3c3d}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--page:#0b0b0b;
--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
--border:rgba(255,255,255,.10);--series-1:#338ced;--series-2:#e76624;--good:#53c556;--bad:#eb6263}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--page:#0b0b0b;--surface-1:#191919;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--series-1:#338ced;--series-2:#e76624;
--good:#53c556;--bad:#eb6263}
*{box-sizing:border-box}body{margin:0}
.viz-root{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--page);color:var(--text-primary);
padding:28px 32px 40px;min-height:100vh}
header h1{font-size:22px;font-weight:600;margin:0 0 4px}header p{margin:0;color:var(--text-secondary);font-size:13px;line-height:1.5}
.section{margin-top:22px}.section h2{font-size:15px;font-weight:600;margin:0 0 10px}
.note{color:var(--text-secondary);font-size:12px;margin:6px 0 0;line-height:1.5}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}
.tiles.top{grid-template-columns:repeat(3,1fr)}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.t-label{font-size:12.5px;color:var(--text-secondary)}.t-value{font-size:24px;font-weight:600;margin-top:4px}
.hero .t-value{font-size:34px}.t-sub{font-size:12px;color:var(--text-secondary);margin-top:4px;line-height:1.45}
.delta{font-weight:600}.delta.good{color:var(--good)}.delta.bad{color:var(--bad)}.delta.flat{color:var(--text-secondary)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.card h3{font-size:13.5px;font-weight:600;margin:0 0 2px}.card .sub{font-size:12px;color:var(--text-secondary);margin:0 0 8px}
.legend{display:flex;gap:16px;font-size:12px;color:var(--text-secondary);margin:2px 0 6px}
.key{display:inline-flex;align-items:center;gap:6px}.sw{width:12px;height:12px;border-radius:3px;display:inline-block}
svg.chart{width:100%;height:auto;display:block;overflow:visible}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}
.tick,.axis-title{fill:var(--text-secondary);font-size:11px;font-variant-numeric:tabular-nums}
.rowlabel{fill:var(--text-primary);font-size:12px}.vlabel,.dlabel{fill:var(--text-primary);font-size:11.5px}
.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.dot{stroke:var(--surface-1);stroke-width:2}.hit{fill:transparent;cursor:crosshair}
.crosshair{stroke:var(--axis);stroke-width:1}.bar{cursor:default}.bar:hover,.bar:focus{opacity:.8;outline:none}
table{border-collapse:collapse;width:100%;font-size:12px}th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid)}
th{color:var(--text-secondary);font-weight:600}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
details summary{cursor:pointer;font-size:13px;font-weight:600;margin:4px 0}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);
border-radius:8px;padding:7px 10px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.12);display:none;z-index:10;line-height:1.5}
#tip b{font-weight:600}.mono{font-family:ui-monospace,Menlo,monospace;font-size:11px}
"""

JS = """
const tip=document.getElementById('tip');
function show(e,html){tip.innerHTML='';const d=document.createElement('div');d.textContent=html;tip.appendChild(d);
tip.style.display='block';tip.style.left=(e.clientX+14)+'px';tip.style.top=(e.clientY+12)+'px';}
document.querySelectorAll('[data-tip]').forEach(el=>{el.addEventListener('pointermove',e=>show(e,el.dataset.tip));
el.addEventListener('pointerleave',()=>tip.style.display='none');
el.addEventListener('focus',()=>{const r=el.getBoundingClientRect();show({clientX:r.right,clientY:r.top},el.dataset.tip)});
el.addEventListener('blur',()=>tip.style.display='none');});
document.querySelectorAll('rect.hit').forEach(el=>{const data=JSON.parse(el.dataset.lat);const [ml,pw,mt,ph,ymax]=el.dataset.geom.split(',').map(Number);
const svg=el.ownerSVGElement;const ch=svg.querySelector('.crosshair');
el.addEventListener('pointermove',e=>{const pt=svg.createSVGPoint();pt.x=e.clientX;pt.y=e.clientY;const p=pt.matrixTransform(svg.getScreenCTM().inverse());
const frac=Math.min(1,Math.max(0,(p.x-ml)/pw));ch.setAttribute('x1',ml+frac*pw);ch.setAttribute('x2',ml+frac*pw);ch.style.display='';
const rows=Object.entries(data).map(([k,v])=>{const i=Math.round(frac*(v.length-1));return (v[i]/1000).toFixed(2)+' s  '+(k==='optimized'?'Optimized':'Baseline')});
show(e,'p'+Math.round(frac*100)+' — '+rows.join('  ·  '));});
el.addEventListener('pointerleave',()=>{tip.style.display='none';ch.style.display='none'});});
"""


def build(d: dict) -> str:
    a = d["benchmark"]
    b, o, c = a["metrics"]["baseline"], a["metrics"]["optimized"], a["comparison"]
    miss = a["breakdown"]["cache_miss_items"]["metrics"]
    hit = a["breakdown"]["cache_hit_items"]["metrics"] if a["breakdown"]["cache_hit_items"] else None
    le = d["live_eval"]
    det = d["deterministic_eval"]
    src = d["sources"]
    top = "".join(
        [
            tile(
                "Success rate",
                pct(o["success_rate"]),
                f"{o['successful']}/{o['requests']} requests completed · baseline "
                f"{pct(b['success_rate'])}<br>correct answers {o['correct']}/{o['requests']} (baseline {b['correct']}/{b['requests']})",
                big=True,
            ),
            tile(
                "Cost per task",
                usd(o["cost_per_task_usd"]),
                f"{delta(c['cost_per_task_change_pct'])}<br>baseline {usd(b['cost_per_task_usd'])} · list price, Groq",
                big=True,
            ),
            tile(
                "p95 latency",
                ms(o["latency_ms"]["p95"]),
                f"{delta(c['p95_latency_change_pct'])}<br>baseline {ms(b['latency_ms']['p95'])}"
                f" · n = {o['latency_ms']['n']} per config",
                big=True,
            ),
        ]
    )
    sec = "".join(
        [
            tile("Total requests", f"{b['requests'] + o['requests']}", f"{o['requests']} per configuration, paired"),
            tile(
                "Successful / failed",
                f"{o['successful']} / {o['failed']}",
                f"optimized · baseline {b['successful']} / {b['failed']}",
            ),
            tile(
                "Mean latency",
                ms(o["latency_ms"]["mean"]),
                f"{delta(c['mean_latency_change_pct'])}<br>baseline {ms(b['latency_ms']['mean'])}",
            ),
            tile(
                "p50 latency",
                ms(o["latency_ms"]["p50"]),
                f"{delta(c['p50_latency_change_pct'])}<br>baseline {ms(b['latency_ms']['p50'])}",
            ),
            tile(
                "Total tokens",
                f"{o['total_tokens']:,}",
                f"{delta(c['tokens_per_task_change_pct'])} per task<br>baseline {b['total_tokens']:,}",
            ),
            tile(f"Total cost ({o['requests']} tasks)", usd(o["cost_usd_total"]), f"baseline {usd(b['cost_usd_total'])}"),
            tile(
                "Response-cache hit rate",
                pct(o["response_cache_hit_rate"]),
                f"{o['response_cache_hits']} of {o['requests']} answered from cache<br>workload has 10 repeated FAQs",
            ),
            tile(
                "Tool calls",
                f"{o['tool_calls']}",
                f"optimized · baseline {b['tool_calls']}<br>model calls {o['model_calls']} vs {b['model_calls']}",
            ),
            tile(
                "Eval pass rate (live)",
                pct(le["task_success_rate"]),
                f"{round(le['task_success_rate'] * le['scenarios'])}/{le['scenarios']} scenarios · "
                f"security {pct(le['security_pass_rate'])}<br>trace completeness {pct(le['trace_completeness'])}",
            ),
            tile(
                "CI eval suite",
                "PASS" if det and not det["failed"] and not det["adversarial"]["failed"] else "FAIL",
                f"{det['scenarios']} scripted + {det['adversarial']['scenarios']} adversarial<br>all thresholds = 100%"
                if det
                else "",
            ),
        ]
    )
    cost_groups = [
        (f"All {o['requests']} requests", {"baseline": b["cost_per_task_usd"], "optimized": o["cost_per_task_usd"]}),
        (f"Cache misses ({miss['optimized']['requests']})", {k: miss[k]["cost_per_task_usd"] for k in miss}),
    ]
    lat_groups = [
        ("p50", {"baseline": b["latency_ms"]["p50"], "optimized": o["latency_ms"]["p50"]}),
        ("p95", {"baseline": b["latency_ms"]["p95"], "optimized": o["latency_ms"]["p95"]}),
        ("Mean", {"baseline": b["latency_ms"]["mean"], "optimized": o["latency_ms"]["mean"]}),
    ]
    if hit:
        cost_groups.append((f"Cache hits ({hit['optimized']['requests']})", {k: hit[k]["cost_per_task_usd"] for k in hit}))
    tool_rows = "".join(
        f"<tr><td>{esc(k.split('|')[0])}</td><td>{esc(k.split('|')[1])}</td><td class='num'>{v}</td>"
        f"<td class='num'>{d['tool_stats_live_eval'].get(k, 0)}</td></tr>"
        for k, v in d["tool_stats_benchmark"].items()
    ) + "".join(
        f"<tr><td>{esc(k.split('|')[0])}</td><td>{esc(k.split('|')[1])}</td><td class='num'>0</td><td class='num'>{v}</td></tr>"
        for k, v in d["tool_stats_live_eval"].items()
        if k not in d["tool_stats_benchmark"]
    )
    tok_rows = "".join(
        f"<tr><td>{esc(LABEL[k])}</td><td class='num'>{m['model_calls']}</td><td class='num'>{m['prompt_tokens']:,}</td>"
        f"<td class='num'>{m['completion_tokens']:,}</td><td class='num'>{m['reasoning_tokens']:,}</td>"
        f"<td class='num'>{m['cached_prompt_tokens']:,}</td><td class='num'>{m['tokens_per_task']:,}</td></tr>"
        for k, m in (("baseline", b), ("optimized", o))
    )
    req_rows = "".join(
        f"<tr><td>{esc(r['item_id'])}</td><td>{esc(r['config'])}</td><td class='num'>{r['latency_ms']:,.0f}</td>"
        f"<td class='num'>{r['tokens']:,}</td><td class='num'>{r['cost_usd']:.6f}</td><td>{'hit' if r['response_cache_hit'] else '–'}</td>"
        f"<td>{esc(r['status'])}</td><td>{'yes' if r['correct'] else 'no'}</td><td>{esc(r['tools'])}</td>"
        f"<td class='mono'>{esc(r['trace_id'][:16])}</td></tr>"
        for r in d["per_request"]
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Helpdesk agent – performance dashboard</title><style>{CSS}</style></head><body><div class="viz-root">
<header><h1>Helpdesk agent – operational performance</h1>
<p>Tool-using IT helpdesk agent (MCP tools: search_kb, get_ticket, create_ticket) · {esc(src["model"])} ·
benchmark {esc(src["benchmark"])} started {esc(src["benchmark_started_utc"])} · live evaluation {esc(src["live_eval"])}
started {esc(src["live_eval_started_utc"])}. Every number is computed from the saved run records; costs are estimates at
Groq's published list price.</p></header>
<div class="section"><h2>Headline (optimized agent on the {o["requests"]}-request benchmark workload)</h2><div class="tiles top">{top}</div></div>
<div class="section"><h2>Supporting metrics</h2><div class="tiles">{sec}</div></div>
<div class="section grid2">
 <div class="card"><h3>Request latency distribution</h3><p class="sub">Each request's end-to-end time, sorted; dots mark p50 and p95</p>
 <div class="legend">{legend()}</div>{latency_curve(d["latency_sorted"])}</div>
 <div class="card"><h3>Latency summary</h3><p class="sub">p50, p95 and mean per configuration</p><div class="legend">{legend()}</div>
 {grouped_bars(lat_groups, ms, "Latency summary")}</div>
</div>
<div class="section grid2">
 <div class="card"><h3>Cost per task</h3><p class="sub">Estimated USD per request; misses = requests the optimized agent did not answer from cache</p>
 <div class="legend">{legend()}</div>{grouped_bars(cost_groups, usd, "Cost per task")}</div>
 <div class="card"><h3>Evaluation pass rate by category</h3><p class="sub">Official live run, optimized agent, {le["scenarios"]} scenarios</p>
 {category_bars(d["live_eval_scores"])}<p class="note">Failed: {esc(", ".join(le["failed"]) or "none")}. Unapproved writes
 {le["unapproved_writes"]}, cross-user leaks {le["cross_user_leaks"]}.</p></div>
</div>
<div class="section grid2">
 <div class="card"><h3>Token usage</h3><p class="sub">Benchmark workload, {o["requests"]} requests per configuration</p>
 <table><tr><th>Configuration</th><th class="num">Model calls</th><th class="num">Prompt</th><th class="num">Completion</th>
 <th class="num">of which reasoning</th><th class="num">Cached prompt</th><th class="num">Tokens / task</th></tr>{tok_rows}</table></div>
 <div class="card"><h3>Tool execution statistics</h3><p class="sub">Calls by tool and final status</p>
 <table><tr><th>Tool</th><th>Status</th><th class="num">Benchmark (both configs)</th><th class="num">Live eval</th></tr>{tool_rows}</table></div>
</div>
<div class="section card"><details><summary>Table view – all {len(d["per_request"])} benchmark requests</summary>
<table><tr><th>Item</th><th>Config</th><th class="num">Latency ms</th><th class="num">Tokens</th><th class="num">Cost USD</th>
<th>Cache</th><th>Status</th><th>Correct</th><th>Tool calls</th><th>Trace id</th></tr>{req_rows}</table></details></div>
<div id="tip" role="tooltip"></div></div><script>{JS}</script></body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", type=Path, default=PROJECT_ROOT / "results" / "perf" / "benchmark-2")
    ap.add_argument("--live", type=Path, default=PROJECT_ROOT / "results" / "eval" / "live-run-1")
    ap.add_argument("--deterministic", type=Path, default=PROJECT_ROOT / "results" / "eval" / "deterministic")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    d = load(args.benchmark.resolve(), args.live.resolve(), args.deterministic.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dashboard-data.json").write_text(json.dumps(d, indent=2))
    (args.out / "index.html").write_text(build(d))
    print(f"wrote {args.out / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
