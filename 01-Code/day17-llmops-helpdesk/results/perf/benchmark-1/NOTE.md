# benchmark-1 – ABORTED, NOT USED FOR ANY RESULT

Started 2026-11-29 08:2x UTC. Stopped after 15 of 60 request records (7 paired items + 1) with a Groq HTTP 429.

Why it is not valid as a measurement:
* The Groq free tier limits `openai/gpt-oss-120b` to **8,000 tokens per minute** (`x-ratelimit-limit-tokens: 8000`,
  checked with one 8-token call afterwards). Interleaving two agents at ~2-3.5k tokens per request exceeded that limit.
* The client had the SDK's hidden retries on (`max_retries=2`), so throttled calls were retried after back-off inside
  `agent.ask` and the waiting time was counted as latency (e.g. W01r1 baseline 30.2 s, W05 baseline 18.8 s), and
  partial throttled attempts inflated token counts (W01r1 baseline 6,104 tokens).
* The 429 that stopped the run was the per-minute limit, not the daily quota (a call right afterwards succeeded).

Kept unchanged as disclosed evidence of the problem. The summary/comparison produced from it during the investigation
were deleted because they mixed throttled and unthrottled measurements. The fix (no hidden retries, pacing from the
rate-limit headers outside the timed section, discarded-and-repeated throttled attempts) is in `perf/benchmark.py`;
the official measurement is `results/perf/benchmark-2/`.

Privacy: the Groq organisation id that appeared in the 429 error text inside `spans.jsonl` was replaced by
`org_<redacted>` (2026-11-29). No other content was changed.
