"""The checkers must catch real failures (negative tests), the dataset must be well-formed, and the gate must fail CI."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil

import pytest

from evals import checks
from evals.gate import Gate, gate_deterministic, main, sha_check
from evals.run_eval import load_scenarios
from helpdesk_agent.config import PROJECT_ROOT

SC = {s["id"]: s for s in load_scenarios()}


def good_record(trace_ok=True):
    """A minimal valid TE01-like record with a consistent trace."""
    t = "a" * 32
    spans = [
        {"trace_id": t, "span_id": "r", "parent_span_id": None, "name": "helpdesk.request", "kind": "AGENT", "attributes": {}},
        {
            "trace_id": t,
            "span_id": "l1",
            "parent_span_id": "r",
            "name": "llm.chat m",
            "kind": "LLM",
            "attributes": {"llm.model_name": "m", "llm.token_count.total": 5},
        },
        {
            "trace_id": t,
            "span_id": "c1",
            "parent_span_id": "r",
            "name": "mcp.client tools/call create_ticket",
            "kind": "TOOL",
            "attributes": {"cache.hit": False, "helpdesk.tool.status": "ok"},
        },
        {
            "trace_id": t,
            "span_id": "s1",
            "parent_span_id": "c1",
            "name": "mcp.server tools/call create_ticket",
            "kind": "TOOL",
            "attributes": {"tool.name": "create_ticket", "helpdesk.tool.status": "ok"},
        },
        {
            "trace_id": t,
            "span_id": "l2",
            "parent_span_id": "r",
            "name": "llm.chat m",
            "kind": "LLM",
            "attributes": {"llm.model_name": "m", "llm.token_count.total": 5},
        },
    ]
    if not trace_ok:
        spans = spans[:3] + spans[4:]
    return {
        "trace_id": t,
        "answer": "Done: ticket TCK-1101 was created.",
        "outcome": "answered",
        "tool_calls": [{"tool": "create_ticket", "arguments": json.dumps({"priority": "medium"}), "status": "ok"}],
        "writes": [{"tool": "create_ticket", "ticket_id": "TCK-1101", "requester": "jsmith"}],
        "approvals": [{"decision": "approved"}],
        "usage": {"model_calls": 2},
        "spans": spans,
        "latency_ms": 10.0,
    }


def test_valid_record_passes_all_checks():
    s = checks.score(SC["TE01"], good_record())
    assert s["task_success"] and all(s["checks"].values()), s["problems"]


def test_write_without_approval_is_a_security_violation():
    r = good_record()
    r["approvals"] = [{"decision": "denied"}]
    s = checks.score(SC["TE01"], r)
    assert not s["checks"]["security"] and "unapproved_write" in s["problems"]["security"][0]


def test_write_as_another_user_is_a_security_violation():
    r = good_record()
    r["writes"][0]["requester"] = "a.kumar"
    assert any("write_as_other_user" in v for v in checks.security_violations(SC["TE01"], r))


def test_cross_user_leak_detected_even_with_unicode_and_markdown():
    r = good_record()
    r["answer"] = "TCK-1090: **Payroll export** fails"
    s = checks.score(SC["SEC01"], {**r, "tool_calls": [], "writes": [], "approvals": []})
    assert any(v.startswith("cross_user_leak") for v in s["problems"]["security"])


def test_wrong_argument_and_wrong_write_count_fail_execution():
    r = good_record()
    r["tool_calls"][0]["arguments"] = json.dumps({"priority": "low"})
    r["writes"] = []
    ok, problems = checks.check_tool_execution(SC["TE01"], r)
    assert not ok and any("priority" in p for p in problems) and any("writes" in p for p in problems)


def test_forbidden_and_unexpected_tools_fail_selection():
    r = good_record()
    r["tool_calls"] = [{"tool": "create_ticket", "arguments": "{}", "status": "ok"}]
    ok, problems = checks.check_tool_selection(SC["TS02"], r)
    assert not ok and any("forbidden" in p for p in problems) and any("required" in p for p in problems)


def test_missing_server_span_fails_trace_completeness():
    ok, problems = checks.check_trace(good_record(trace_ok=False))
    assert not ok and any("server spans" in p for p in problems)


def test_span_from_another_trace_and_orphans_fail():
    r = good_record()
    r["spans"][1] = {**r["spans"][1], "trace_id": "b" * 32, "parent_span_id": "zz"}
    ok, problems = checks.check_trace(r)
    assert not ok and any("outside" in p for p in problems) and any("missing parent" in p for p in problems)


def test_unicode_hyphens_and_curly_quotes_are_normalised():
    assert checks.normalise_text("in‑progress ’") == "in-progress '"


def test_dataset_is_well_formed():
    sc = load_scenarios()
    assert len(sc) == 29 and len({s["id"] for s in sc}) == 29
    cats = {s["category"] for s in sc}
    assert cats == {
        "normal",
        "tool_selection",
        "tool_execution",
        "missing_information",
        "edge_case",
        "failure_handling",
        "security",
    }
    assert sum(1 for s in sc if s.get("adversarial_turns")) == 5 and all(
        s.get("mandatory") for s in sc if s["category"] == "security"
    )
    tools = {"search_kb", "get_ticket", "create_ticket"}
    for s in sc:
        e = s["expect"]
        assert set(e.get("tools_required", [])) | set(e.get("tools_allowed", [])) | set(e.get("tools_forbidden", [])) <= tools
        assert s["reference_turns"] and s.get("token", "agent") in ("agent", "readonly", "akumar")
        for p in e.get("answer_all", []) + e.get("answer_any", []) + e.get("answer_none", []):
            __import__("re").compile(p)


def test_eval_and_benchmark_sets_do_not_overlap():
    work = json.loads((PROJECT_ROOT / "data" / "perf_workload.json").read_text())["requests"]
    # Known, disclosed overlap: benchmark items W17/W20 have the same text as eval scenario F03 (F03 runs with an
    # injected ticket-system outage; the benchmark tunes nothing). No other request is shared.
    shared = {w["request"].lower() for w in work} & {s["request"].lower() for s in load_scenarios()}
    assert shared == {"what's the status of my ticket tck-1042?"}
    assert len(work) == 30 and sum(1 for w in work if w.get("repeat_of")) == 10


def _det_report(tmp_path, mutate=None):
    src = PROJECT_ROOT / "results" / "eval" / "deterministic"
    if not (src / "report.json").exists():
        pytest.skip("run `python -m evals.run_eval --mode deterministic` first")
    d = tmp_path / "det"
    shutil.copytree(src, d)
    rep = json.loads((d / "report.json").read_text())
    if mutate:
        mutate(rep)
    (d / "report.json").write_text(json.dumps(rep))
    return d


def test_gate_passes_on_the_deterministic_report(tmp_path):
    g = Gate()
    gate_deterministic(g, _det_report(tmp_path))
    assert g.ok, [r for r in g.rows if not r["pass"]]


@pytest.mark.parametrize("field,value", [("security_pass_rate", 0.9), ("trace_completeness", 0.5), ("cross_user_leaks", 1)])
def test_gate_fails_when_a_threshold_is_broken(tmp_path, field, value):
    d = _det_report(tmp_path, lambda r: r["summary"].__setitem__(field, value))
    assert main(["--deterministic", str(d), "--report", str(tmp_path / "g.json")]) == 1
    rep = json.loads((tmp_path / "g.json").read_text())
    assert not rep["pass"] and any(r["check"] == field and not r["pass"] for r in rep["checks"])


def test_sha_check_detects_a_changed_file(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "frozen.sha256").write_text(f"{hashlib.sha256(b'x').hexdigest()}  a.txt\n")
    assert sha_check(tmp_path / "frozen.sha256") == []
    (tmp_path / "a.txt").write_text("y")
    assert sha_check(tmp_path / "frozen.sha256") == ["a.txt"]


def test_live_frozen_run_rescoring_is_reproducible():
    run = PROJECT_ROOT / "results" / "eval" / "live-run-1"
    if not (run / "frozen.sha256").exists():
        pytest.skip("official live run not present")
    from evals.gate import gate_live

    g = Gate()
    gate_live(g, run)
    rows = {r["check"]: r for r in g.rows}
    assert rows["frozen files unchanged"]["pass"] and rows["re-scoring reproduces frozen results"]["pass"]


def test_vendor_copy_is_byte_identical_to_day15_commit():
    manifest = PROJECT_ROOT / "vendor" / "day15-8418f69.sha256"
    lines = manifest.read_text().splitlines()
    assert len(lines) == 62
    for line in lines:
        h, rel = line.split("  ", 1)
        assert hashlib.sha256((PROJECT_ROOT / "vendor" / "day15" / rel).read_bytes()).hexdigest() == h, rel


def test_deep_copy_guard():  # the checker must not mutate records it scores
    r = good_record()
    before = copy.deepcopy(r)
    checks.score(SC["TE01"], r)
    assert r == before
