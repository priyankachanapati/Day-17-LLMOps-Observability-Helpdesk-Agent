#!/usr/bin/env bash
# Final verification for Day 17 (no model calls). Prints PASS/FAIL per check; exit code 1 if any check fails.
#   bash scripts/final_verification.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
ROOT=$(cd ../.. && pwd)               # Day-17/
TRAINING=$(cd "$ROOT/.." && pwd)      # AI-Engineering-Training/
fails=0
check() { local name="$1"; shift; if "$@" >/tmp/day17-check.log 2>&1; then printf 'PASS  %s\n' "$name"; else printf 'FAIL  %s\n' "$name"; tail -5 /tmp/day17-check.log | sed 's/^/      /'; fails=$((fails+1)); fi; }
summary() { tail -1 /tmp/day17-check.log | sed 's/^/      -> /'; }

check "vendor/day15 byte-identical to Day 15 commit 8418f69 (62 files)" bash -c "cd vendor/day15 && shasum -a 256 -c ../day15-8418f69.sha256 --quiet"
check "live-run-1 frozen files unchanged (SHA-256)" bash -c "cd results/eval/live-run-1 && shasum -a 256 -c frozen.sha256 --quiet"
check "benchmark-2 frozen files unchanged (SHA-256)" bash -c "cd results/perf/benchmark-2 && shasum -a 256 -c frozen.sha256 --quiet"
check "ruff lint clean" .venv/bin/ruff check .
check "pytest (offline: tracing, MCP, agent, eval checks, optimisations, dashboard)" $PY -m pytest -q -p no:cacheprovider tests; summary
check "eval suite, CI mode (29 reference + 5 adversarial, real MCP server)" $PY -m evals.run_eval --mode deterministic --out results/ci/eval-deterministic; summary
check "CI gate: pre-registration + CI suite + frozen live run + frozen benchmark" $PY -m evals.gate --deterministic results/ci/eval-deterministic --live results/eval/live-run-1 --benchmark results/perf/benchmark-2 --report results/ci/gate-report.json
grep -oE "Result: [A-Z]+[*]+ [(][0-9]+/[0-9]+ checks passed[)]" /tmp/day17-check.log | sed 's/^/      -> /'
check "dashboard rebuilds from saved results" $PY -m dashboard.build_dashboard
check "secret scan of tracked files (0 API keys, tokens, account ids)" bash -c "cd '$ROOT' && ! git ls-files -z | xargs -0 grep -nE 'gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|org_[A-Za-z0-9]{12,}' -- 2>/dev/null"
check ".env not tracked" bash -c "cd '$ROOT' && ! git ls-files | grep -E '(^|/)\.env$'"
DAY15="$TRAINING/Day-15/01-Code/day15-mcp-memory-multiagent"
if [ -x "$DAY15/.venv/bin/python" ]; then
  check "Day 15 project still passes its own tests (its own venv; Day 12-14 code inside)" bash -c "cd '$DAY15' && .venv/bin/python -m pytest -q -p no:cacheprovider"; summary
fi
SINCE="2026-11-29 13:14:00"   # Day 17 session start (local time, before Day-17/ was created at 13:24); Day 15 tests above only write ignored caches
for d in 12 13 14 15 16; do
  check "Day $d: no file modified since the Day 17 session started" bash -c \
    "test -z \"\$(find '$TRAINING/Day-$d' -type f -newermt '$SINCE' -not -path '*/.venv/*' -not -path '*/__pycache__/*' -not -path '*/.pytest_cache/*' -not -name '*.pyc' -not -path '*/.chroma*' -not -name '.DS_Store' | head -5)\""
done
echo
if [ "$fails" -eq 0 ]; then echo "ALL CHECKS PASSED"; else echo "$fails CHECK(S) FAILED"; fi
exit $(( fails > 0 ))
