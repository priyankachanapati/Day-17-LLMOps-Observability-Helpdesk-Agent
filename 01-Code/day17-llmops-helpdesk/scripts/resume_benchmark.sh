#!/usr/bin/env bash
# Resume the official benchmark until it completes. Groq's free tier allows 200,000 tokens per rolling 24 h per model;
# when that is used up the benchmark stops cleanly (exit 3) and this loop retries every 15 minutes.
# Usage: DAY17_ENV_FILE=... HELPDESK_OTLP_ENDPOINT=localhost:4317 bash scripts/resume_benchmark.sh results/perf/benchmark-2
set -u
OUT="${1:-results/perf/benchmark-2}"
cd "$(dirname "$0")/.."
for attempt in $(seq 1 40); do
  echo "=== $(date -u +%FT%TZ) attempt $attempt"
  .venv/bin/python -u -m perf.benchmark --out "$OUT" --resume
  code=$?
  if [ "$code" -eq 0 ]; then echo "=== complete"; exit 0; fi
  if [ "$code" -ne 3 ]; then echo "=== benchmark failed (exit $code)"; exit "$code"; fi
  sleep 900
done
echo "=== gave up after 40 attempts"; exit 1
