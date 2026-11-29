"""Benchmark analysis and dashboard: every shown number must be derivable from the saved request records."""

from __future__ import annotations

import json

import pytest

from dashboard.build_dashboard import build, load
from helpdesk_agent.config import PROJECT_ROOT
from perf.analyze import analyse

LIVE = PROJECT_ROOT / "results" / "eval" / "live-run-1"
DET = PROJECT_ROOT / "results" / "eval" / "deterministic"


def rec(item, config, i, ms, cost, tokens, hit=False, correct=True, status="success"):
    calls = [] if hit else [{"tool": "search_kb", "status": "ok", "arguments": "{}"}]
    return {
        "item_id": item,
        "config": config,
        "index": i,
        "kind": "kb",
        "latency_ms": ms,
        "status": status,
        "correct": correct,
        "response_cache_hit": hit,
        "trace_id": f"{i:032x}",
        "tool_calls": calls,
        "usage": {
            "model_calls": 0 if hit else 2,
            "prompt_tokens": tokens - 100 if tokens else 0,
            "completion_tokens": 100 if tokens else 0,
            "total_tokens": tokens,
            "cached_tokens": 0,
            "reasoning_tokens": 40 if tokens else 0,
            "cost_usd": cost,
        },
    }


@pytest.fixture
def bench(tmp_path):
    rows = [
        rec("A", "baseline", 0, 2000, 0.0004, 2200),
        rec("A", "optimized", 0, 1500, 0.0003, 1900),
        rec("B", "baseline", 1, 3000, 0.0005, 2400),
        rec("B", "optimized", 1, 1000, 0.0002, 1500),
        rec("Ar", "baseline", 2, 2500, 0.0004, 2200),
        rec("Ar", "optimized", 2, 1, 0.0, 0, hit=True),
        rec("C", "baseline", 3, 9000, 0.0009, 3600, correct=False),
        rec("C", "optimized", 3, 2000, 0.0003, 1800),
    ]
    (tmp_path / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "run-meta.json").write_text(json.dumps({"started_utc": "2026-11-29T00:00:00+00:00"}))
    return tmp_path


def test_analysis_metrics_and_comparison(bench):
    a = analyse(bench)
    b, o, c = a["metrics"]["baseline"], a["metrics"]["optimized"], a["comparison"]
    assert b["cost_per_task_usd"] == pytest.approx(0.0022 / 4) and o["cost_per_task_usd"] == pytest.approx(0.0008 / 4)
    assert c["cost_per_task_change_pct"] == pytest.approx(-63.6, abs=0.05)
    assert b["latency_ms"]["p95"] == pytest.approx(8100.0) and o["latency_ms"]["p50"] == pytest.approx(1250.0)
    assert (b["correct"], o["correct"]) == (3, 4) and o["response_cache_hits"] == 1 and o["response_cache_hit_rate"] == 0.25
    assert a["breakdown"]["optimized_cache_hit_items"] == ["Ar"]
    assert a["breakdown"]["cache_miss_items"]["metrics"]["optimized"]["requests"] == 3


def test_unpaired_requests_are_excluded(bench):
    with (bench / "requests.jsonl").open("a") as f:
        f.write(json.dumps(rec("D", "baseline", 4, 50000, 0.01, 9000)) + "\n")
    a = analyse(bench)
    assert a["paired_items"] == 4 and a["metrics"]["baseline"]["requests"] == 4


@pytest.mark.skipif(not (LIVE / "report.json").exists(), reason="live run not present")
def test_dashboard_numbers_come_from_the_sources(bench):
    d = load(bench, LIVE, DET)
    a = analyse(bench)
    assert d["benchmark"]["metrics"] == a["metrics"]
    live = json.loads((LIVE / "report.json").read_text())["summary"]
    assert d["live_eval"]["task_success_rate"] == live["task_success_rate"] and d["live_eval"]["failed"] == live["failed"]
    assert len(d["per_request"]) == 8 and d["latency_sorted"]["optimized"] == sorted([1500, 1000, 1, 2000])
    html = build(d)
    o = a["metrics"]["optimized"]
    for shown in (f"${o['cost_per_task_usd']:.6f}", "Success rate", "p95 latency", "Cost per task", "Table view"):
        assert shown in html
    assert "<script>" in html and html.count("<svg") == 4
