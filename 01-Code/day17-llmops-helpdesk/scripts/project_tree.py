"""Print the project structure (what a reviewer needs; venvs, caches and the local trace store are skipped).

python scripts/project_tree.py
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {
    ".venv",
    ".venv-phoenix",
    ".phoenix",
    ".chroma-index",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".DS_Store",
    ".env",
    "ci",
    "ask-server.log",
}  # git-ignored local files (secrets, CI outputs, logs) are not part of the repository
COLLAPSE = {
    "vendor/day15": "Day 15 MCP server + agent, Day 12-14 RAG/helpdesk (byte-identical copies, 62 files)",
    "results/eval/live-run-1": None,
    "results/perf/benchmark-1": None,
    "results/perf/benchmark-2": None,
    "results/eval/deterministic": None,
    "results/pilot": None,
    "results/demo": None,
    "results/dashboard": None,
}
NOTES = {
    "helpdesk_agent": "traced agent, MCP client/server tracing, models, pricing, caches",
    "evals": "eval suite: checks, runner, thresholds, CI gate",
    "perf": "benchmark (baseline vs optimized), analysis, percentiles",
    "dashboard": "performance dashboard builder",
    "data": "eval scenarios (29) + benchmark workload (30)",
    "tests": "pytest (offline)",
    "results": "frozen runs, reports, dashboard",
}


def walk(d: Path, prefix: str = "", rel: str = "") -> None:
    items = sorted((p for p in d.iterdir() if p.name not in SKIP), key=lambda p: (p.is_file(), p.name))
    for i, p in enumerate(items):
        last = i == len(items) - 1
        r = f"{rel}{p.name}"
        note = NOTES.get(r)
        if p.is_dir() and r in COLLAPSE:
            n = sum(1 for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
            print(f"{prefix}{'└── ' if last else '├── '}{p.name}/  ({COLLAPSE[r] or f'{n} files'})")
            continue
        print(f"{prefix}{'└── ' if last else '├── '}{p.name}{'/' if p.is_dir() else ''}{'   # ' + note if note else ''}")
        if p.is_dir():
            walk(p, prefix + ("    " if last else "│   "), r + "/")


if __name__ == "__main__":
    print(f"{ROOT.name}/")
    walk(ROOT)
