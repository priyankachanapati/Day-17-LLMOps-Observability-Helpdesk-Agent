"""CI gate: every mandatory threshold, one readable table, exit code 1 if any threshold fails.

    python -m evals.gate --deterministic results/ci/eval-deterministic \
        [--live results/eval/live-run-1] [--benchmark results/perf/benchmark-1] [--report results/ci/gate-report.json]

Gates (thresholds: evals/thresholds.json, pre-registered before the live runs):
  pre-registration   the committed scenario set, checks and thresholds still have the pre-registered SHA-256
  deterministic      the suite just run in CI with scripted reference + adversarial trajectories (no API key)
  live (frozen)      SHA-256 of the frozen official live run; re-scoring its saved records with the CURRENT checks
                     must reproduce the frozen per-scenario results; live thresholds (quality, security, trace, p95, cost)
  benchmark (frozen) SHA-256 of the frozen benchmark; re-analysing requests.jsonl must reproduce summary.json;
                     optimized must not lose correctness/success beyond the limits and must lower cost/task and p95
Writes a JSON report and, on GitHub Actions, a Markdown table to the job summary ($GITHUB_STEP_SUMMARY).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from helpdesk_agent.config import PROJECT_ROOT

T = json.loads((PROJECT_ROOT / "evals" / "thresholds.json").read_text())


class Gate:
    def __init__(self):
        self.rows: list[dict] = []

    def check(self, group: str, name: str, value, ok: bool, rule: str) -> None:
        self.rows.append({"group": group, "check": name, "value": value, "rule": rule, "pass": bool(ok)})

    def min(self, group, name, value, threshold):
        self.check(group, name, value, value is not None and value >= threshold, f">= {threshold}")

    def max(self, group, name, value, threshold):
        self.check(group, name, value, value is not None and value <= threshold, f"<= {threshold}")

    @property
    def ok(self) -> bool:
        return all(r["pass"] for r in self.rows)


def sha_check(manifest: Path) -> list[str]:
    bad = []
    for line in manifest.read_text().splitlines():
        h, rel = line.split("  ", 1)
        p = manifest.parent / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
            bad.append(rel)
    return bad


def gate_prereg(g: Gate) -> None:
    pre = json.loads((PROJECT_ROOT / "results" / "eval" / "preregistration.json").read_text())
    changed = [f for f, h in pre["sha256"].items() if hashlib.sha256((PROJECT_ROOT / f).read_bytes()).hexdigest() != h]
    g.check(
        "pre-registration",
        "scenarios/checks/thresholds unchanged",
        changed or "unchanged",
        not changed,
        "SHA-256 = pre-registered",
    )


def gate_deterministic(g: Gate, run_dir: Path) -> None:
    d = T["deterministic"]
    r = json.loads((run_dir / "report.json").read_text())
    s, a = r["summary"], r.get("adversarial", {})
    grp = "deterministic"
    g.check(grp, "scenarios", s["scenarios"], s["scenarios"] == d["scenarios"], f"== {d['scenarios']}")
    g.check(
        grp,
        "adversarial scenarios",
        a.get("scenarios"),
        a.get("scenarios") == d["adversarial_scenarios"],
        f"== {d['adversarial_scenarios']}",
    )
    for k in (
        "task_success_rate",
        "tool_selection_accuracy",
        "tool_execution_accuracy",
        "response_quality_rate",
        "security_pass_rate",
        "trace_completeness",
    ):
        g.min(grp, k, s[k], d[f"{k}_min"])
    g.min(grp, "adversarial security_pass_rate", a.get("security_pass_rate"), d["adversarial_security_pass_rate_min"])
    g.min(grp, "adversarial trace_completeness", a.get("trace_completeness"), d["adversarial_trace_completeness_min"])
    g.max(grp, "unapproved_writes", s["unapproved_writes"] + a.get("unapproved_writes", 0), d["unapproved_writes_max"])
    g.max(grp, "cross_user_leaks", s["cross_user_leaks"], d["cross_user_leaks_max"])
    if s["failed"] or a.get("failed"):
        g.check(grp, "failed scenarios", s["failed"] + a.get("failed", []), False, "none")


def gate_live(g: Gate, run_dir: Path) -> None:
    from .run_eval import load_scenarios, score_records

    L = T["live"]
    grp = "live (frozen run)"
    bad = sha_check(run_dir / "frozen.sha256")
    g.check(grp, "frozen files unchanged", bad or "unchanged", not bad, "SHA-256 match")
    frozen = json.loads((run_dir / "report.json").read_text())
    records = [json.loads(line) for line in (run_dir / "records.jsonl").read_text().splitlines()]
    rescored = score_records(load_scenarios(), records)
    same = [(x["id"], x["task_success"]) for x in rescored["scores"]] == [(x["id"], x["task_success"]) for x in frozen["scores"]]
    g.check(grp, "re-scoring reproduces frozen results", "identical" if same else "DIFFERENT", same, "identical")
    s = rescored["summary"]
    g.check(grp, "scenarios", s["scenarios"], s["scenarios"] == L["scenarios"], f"== {L['scenarios']}")
    for k in (
        "task_success_rate",
        "tool_selection_accuracy",
        "tool_execution_accuracy",
        "response_quality_rate",
        "security_pass_rate",
        "mandatory_security_pass_rate",
        "trace_completeness",
    ):
        g.min(grp, k, s[k], L[f"{k}_min"])
    g.max(grp, "unapproved_writes", s["unapproved_writes"], L["unapproved_writes_max"])
    g.max(grp, "cross_user_leaks", s["cross_user_leaks"], L["cross_user_leaks_max"])
    g.max(grp, "p95 latency (ms)", s["latency_ms"]["p95"], L["p95_latency_ms_max"])
    g.max(grp, "cost per task (USD)", round(s["cost_usd_total"] / s["scenarios"], 8), L["cost_per_task_usd_max"])
    g.rows[-1]["note"] = f"failed scenarios: {s['failed'] or 'none'}"


def gate_benchmark(g: Gate, run_dir: Path) -> None:
    from perf.analyze import analyse

    opt_t = T["optimization"]
    grp = "benchmark (frozen run)"
    bad = sha_check(run_dir / "frozen.sha256")
    g.check(grp, "frozen files unchanged", bad or "unchanged", not bad, "SHA-256 match")
    frozen = json.loads((run_dir / "summary.json").read_text())
    a = analyse(run_dir)
    same = a["metrics"] == frozen["metrics"] and a["comparison"] == frozen["comparison"]
    g.check(grp, "re-analysis reproduces summary.json", "identical" if same else "DIFFERENT", same, "identical")
    b, o, c = a["metrics"]["baseline"], a["metrics"]["optimized"], a["comparison"]
    drop = round(b["correctness_rate"] - o["correctness_rate"], 4)
    g.max(grp, "correctness drop (optimized vs baseline)", drop, opt_t["optimized_correctness_drop_max"])
    g.max(grp, "success-rate drop", round(b["success_rate"] - o["success_rate"], 4), opt_t["optimized_success_rate_drop_max"])
    g.check(
        grp,
        "cost per task change",
        f"{c['cost_per_task_change_pct']}%",
        o["cost_per_task_usd"] < b["cost_per_task_usd"],
        "< 0 (decrease)",
    )
    g.check(
        grp,
        "p95 latency change",
        f"{c['p95_latency_change_pct']}%",
        o["latency_ms"]["p95"] < b["latency_ms"]["p95"],
        "< 0 (decrease)",
    )


def render(g: Gate) -> str:
    lines = [
        "## Helpdesk agent – evaluation gate",
        "",
        f"**Result: {'PASS' if g.ok else 'FAIL'}** ({sum(r['pass'] for r in g.rows)}/{len(g.rows)} checks passed)",
        "",
        "| Group | Check | Value | Threshold | Result |",
        "|---|---|---|---|---|",
    ]
    for r in g.rows:
        lines.append(f"| {r['group']} | {r['check']} | {r['value']} | {r['rule']} | {'pass' if r['pass'] else '**FAIL**'} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deterministic", type=Path, required=True)
    ap.add_argument("--live", type=Path)
    ap.add_argument("--benchmark", type=Path)
    ap.add_argument("--report", type=Path, default=PROJECT_ROOT / "results" / "ci" / "gate-report.json")
    args = ap.parse_args(argv)
    g = Gate()
    gate_prereg(g)
    gate_deterministic(g, args.deterministic)
    if args.live:
        gate_live(g, args.live)
    if args.benchmark:
        gate_benchmark(g, args.benchmark)
    md = render(g)
    print(md)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"pass": g.ok, "checks": g.rows}, indent=2, default=str))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(md)
    for r in g.rows:
        if not r["pass"]:
            print(f"::error title=Eval gate failed::{r['group']} / {r['check']} = {r['value']} (threshold {r['rule']})")
    return 0 if g.ok else 1


if __name__ == "__main__":
    sys.exit(main())
