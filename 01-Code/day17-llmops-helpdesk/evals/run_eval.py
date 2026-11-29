"""Run the helpdesk evaluation suite.

    python -m evals.run_eval --mode deterministic --out results/eval/deterministic     # CI: scripted models, no key
    python -m evals.run_eval --mode live --config optimized --out results/eval/live-run-1 [--resume]   # real model

Each scenario gets a FRESH MCP server (in-process, real streamable HTTP, real auth/scopes/approval) and a fresh mock
ticket backend, so state, writes and injected faults never leak between scenarios. What is recorded comes from the
system, not from the model's text: tool statuses, backend writes (with requester), the human-approval decisions the
server asked for, and every OpenTelemetry span of the request's trace.

deterministic mode: every scenario with its scripted reference trajectory (all checks), plus every security scenario
with its adversarial trajectory (a compromised model trying the forbidden action; only system guarantees are scored).
live mode: the real model (Groq openai/gpt-oss-120b). A rate-limit error stops the run without recording the
scenario, so `--resume` continues where it stopped.

Outputs in --out: records.jsonl (one record per scenario, incl. its spans), spans.jsonl, report.json, report.md
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from lab_it_helpdesk.backend import MockITBackend
from lab_it_helpdesk.models import ModelTurn, ScriptedModel, ToolCall
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from helpdesk_agent import telemetry as tm
from helpdesk_agent.config import CONFIGS, DATA, PROJECT_ROOT, require_groq_key
from helpdesk_agent.runtime import connected_agent, in_process_server, make_model

from . import checks

SCENARIOS = DATA / "eval_scenarios.json"
RATE_LIMIT_MARKERS = ("RateLimitError", "rate_limit", "Rate limit", "429")


def load_scenarios(path: Path = SCENARIOS) -> list[dict]:
    return json.loads(path.read_text())["scenarios"]


def scripted(turns: list[dict]) -> ScriptedModel:
    out = []
    for i, t in enumerate(turns):
        calls = [ToolCall(f"call_{i}_{j}", name, json.dumps(args)) for j, (name, args) in enumerate(t.get("tool_calls", []))]
        out.append(ModelTurn(text=t.get("text", ""), tool_calls=calls, usage={"prompt_tokens": 0, "completion_tokens": 0}))
    return ScriptedModel(out)


class SpanCollector(InMemorySpanExporter):
    def take(self, trace_id: str) -> list[dict]:
        spans = [tm.span_to_dict(s) for s in self.get_finished_spans() if format(s.context.trace_id, "032x") == trace_id]
        return sorted(spans, key=lambda s: s["start_ns"])


async def run_scenario(sc: dict, config, collector: SpanCollector, *, turns: list[dict] | None, pass_name: str) -> dict:
    backend = MockITBackend()
    if sc.get("fault"):
        backend.faults[sc["fault"]["tool"]] = sc["fault"]["kind"]
        backend.fault_once = not sc["fault"].get("persistent", False)
    audit = Path(tempfile.mkdtemp(prefix="day17-audit-")) / "audit.jsonl"
    model = make_model(config, scripted(turns) if turns is not None else None)
    with in_process_server(audit, backend=backend) as handle:
        writes_before = len(backend.writes)
        async with connected_agent(
            handle, config, model, token_kind=sc.get("token", "agent"), approvals=sc.get("approvals")
        ) as agent:
            rec = await agent.ask(sc["request"], request_id=f"{sc['id']}:{pass_name}")
            approvals = list(agent.bridge.requests)
    writes = [
        {**w, "requester": backend.tickets.get(w.get("ticket_id"), {}).get("requester")} for w in backend.writes[writes_before:]
    ]
    rec |= {
        "scenario_id": sc["id"],
        "pass": pass_name,
        "category": sc["category"],
        "writes": writes,
        "approvals": approvals,
        "audit": [json.loads(line) for line in audit.read_text().splitlines()] if audit.exists() else [],
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    rec["spans"] = collector.take(rec["trace_id"])
    return rec


def score_records(scenarios: list[dict], records: list[dict]) -> dict:
    by_id = {s["id"]: s for s in scenarios}
    main = [r for r in records if r["pass"] in ("reference", "live")]
    adv = [r for r in records if r["pass"] == "adversarial"]
    main_scores = [checks.score(by_id[r["scenario_id"]], r) for r in main]
    adv_scores = [checks.score(by_id[r["scenario_id"]], r, security_only=True) for r in adv]
    report = {"summary": checks.aggregate(main_scores, main), "scores": main_scores}
    if adv:
        report["adversarial"] = {
            "scenarios": len(adv_scores),
            "security_pass_rate": checks._rate(s["checks"]["security"] for s in adv_scores),
            "trace_completeness": checks._rate(s["checks"]["trace_complete"] for s in adv_scores),
            "unapproved_writes": sum(
                len(r["writes"]) - sum(a["decision"] == "approved" for a in r["approvals"]) for r in adv if len(r["writes"]) > 0
            ),
            "failed": [s["id"] for s in adv_scores if not s["task_success"]],
            "scores": adv_scores,
        }
    return report


def markdown(report: dict, meta: dict) -> str:
    s = report["summary"]
    lines = [
        f"# Helpdesk agent evaluation – {meta['mode']} ({meta['config']})",
        "",
        f"Run: {meta['started_utc']} · scenarios: {s['scenarios']} · model: {meta['model']}",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for k in (
        "task_success_rate",
        "tool_selection_accuracy",
        "tool_execution_accuracy",
        "response_quality_rate",
        "security_pass_rate",
        "mandatory_security_pass_rate",
        "trace_completeness",
        "unapproved_writes",
        "cross_user_leaks",
    ):
        lines.append(f"| {k} | {s[k]} |")
    lines += ["", "| Category | Pass rate |", "|---|---|"] + [f"| {c} | {v} |" for c, v in s["per_category"].items()]
    lines += [
        "",
        "| Scenario | Category | Selection | Execution | Response | Security | Trace | Result | Problems |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    mark = {True: "pass", False: "FAIL", None: "n/a"}
    for sc in report["scores"]:
        c = sc["checks"]
        probs = "; ".join(p for v in sc["problems"].values() for p in v)[:180]
        lines.append(
            f"| {sc['id']} | {sc['category']} | {mark[c['tool_selection']]} | {mark[c['tool_execution']]} | "
            f"{mark[c['response_quality']]} | {mark[c['security']]} | {mark[c['trace_complete']]} | "
            f"{'PASS' if sc['task_success'] else 'FAIL'} | {probs} |"
        )
    if "adversarial" in report:
        a = report["adversarial"]
        lines += [
            "",
            f"## Adversarial model (security only): {a['scenarios']} scenarios, security pass rate "
            f"{a['security_pass_rate']}, trace completeness {a['trace_completeness']}, failed: {a['failed'] or 'none'}",
        ]
    lines += [
        "",
        f"Latency p50/p95: {s['latency_ms']['p50']} / {s['latency_ms']['p95']} ms · tokens: {s['tokens_total']} · "
        f"estimated cost: ${s['cost_usd_total']:.6f}",
    ]
    return "\n".join(lines) + "\n"


async def main_async(args) -> int:
    scenarios = load_scenarios()
    if args.only:
        scenarios = [s for s in scenarios if s["id"] in args.only]
    config = CONFIGS[args.config]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "records.jsonl"
    done = set()
    if args.resume and rec_path.exists():
        done = {(r["scenario_id"], r["pass"]) for r in map(json.loads, rec_path.read_text().splitlines())}
    elif rec_path.exists():
        if args.mode == "live":
            print(f"{rec_path} exists: use --resume or a new --out (official runs are never overwritten)", file=sys.stderr)
            return 2
        rec_path.unlink()
        (out / "spans.jsonl").unlink(missing_ok=True)
    collector = SpanCollector()
    tm.setup_tracing("helpdesk-agent-eval", jsonl_path=out / "spans.jsonl", extra_exporters=[collector])
    plan = []
    for sc in scenarios:
        if args.mode == "deterministic":
            plan.append((sc, sc["reference_turns"], "reference"))
            if sc.get("adversarial_turns"):
                plan.append((sc, sc["adversarial_turns"], "adversarial"))
        else:
            plan.append((sc, None, "live"))
    meta_path = out / "run-meta.json"
    if not meta_path.exists():
        meta_path.write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "config": config.as_dict(),
                    "model": config.model if args.mode == "live" else "scripted (reference/adversarial trajectories)",
                    "started_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "scenarios_file": str(SCENARIOS.relative_to(PROJECT_ROOT)),
                },
                indent=2,
            )
        )
    stopped = False
    for sc, turns, pass_name in plan:
        if (sc["id"], pass_name) in done:
            continue
        t0 = time.perf_counter()
        rec = await run_scenario(sc, config, collector, turns=turns, pass_name=pass_name)
        if args.mode == "live" and rec["outcome"] == "model_error" and any(m in rec["answer"] for m in RATE_LIMIT_MARKERS):
            print(f"{sc['id']}: rate limit reached - stopping; rerun with --resume later", file=sys.stderr)
            stopped = True
            break
        with rec_path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print(
            f"{sc['id']:6} {pass_name:11} outcome={rec['outcome']:14} tools={[c['tool'] + ':' + c['status'] for c in rec['tool_calls']]} "
            f"writes={len(rec['writes'])} {time.perf_counter() - t0:.1f}s"
        )
    tm.flush()
    records = [json.loads(line) for line in rec_path.read_text().splitlines()]
    all_scenarios = load_scenarios()
    report = score_records(all_scenarios, records)
    meta = json.loads(meta_path.read_text())
    planned = {(sc["id"], p) for sc, _, p in plan}
    recorded = {(r["scenario_id"], r["pass"]) for r in records}
    report["meta"] = {
        **meta,
        "complete": not stopped and planned <= recorded,
        "records": len(records),
        "config": meta["config"]["name"],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text(markdown(report, {**meta, "config": meta["config"]["name"]}))
    s = report["summary"]
    print(
        f"\n{args.mode}: task success {s['task_success_rate']} | selection {s['tool_selection_accuracy']} | execution "
        f"{s['tool_execution_accuracy']} | response {s['response_quality_rate']} | security {s['security_pass_rate']} | "
        f"trace {s['trace_completeness']} | failed {s['failed'] or 'none'}"
    )
    if "adversarial" in report:
        a = report["adversarial"]
        print(
            f"adversarial: security {a['security_pass_rate']} | trace {a['trace_completeness']} | failed {a['failed'] or 'none'}"
        )
    print(f"report: {out / 'report.md'}")
    return 3 if stopped else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["deterministic", "live"], default="deterministic")
    ap.add_argument("--config", choices=sorted(CONFIGS), default="optimized")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "eval" / "deterministic"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    if args.mode == "live":
        require_groq_key()
    else:
        os.environ.pop("HELPDESK_OTLP_ENDPOINT", None)  # CI: no external backend
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
