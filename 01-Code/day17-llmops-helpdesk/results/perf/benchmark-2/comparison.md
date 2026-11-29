# Benchmark benchmark-2: baseline vs optimized (30 paired requests)

| Metric | Baseline | Optimized | Change |
|---|---|---|---|
| Requests | 30 | 30 |  |
| Success rate | 1.0 | 1.0 | +0.0 pts |
| Correct answers | 30/30 | 30/30 | +0.0 pts |
| Model calls | 60 | 40 | -33.3% |
| Prompt tokens | 60570 | 35769 | -40.9% |
| Completion tokens (incl. reasoning) | 3998 | 1688 | -57.8% |
| Tokens per task | 2152.3 | 1248.6 | -42.0% |
| Cost per task (USD) | 0.000350 | 0.000197 | -43.6% |
| Total cost (USD) | 0.010486 | 0.005917 | -43.6% |
| Latency p50 (ms) | 1328.6 | 1074.5 | -19.1% |
| Latency p95 (ms) | 2236.6 | 2197.5 | -1.7% |
| Latency mean (ms) | 1422.8 | 914.1 | -35.8% |
| Response-cache hit rate | 0.0 | 0.3333 |  |

## Requests the optimized agent did NOT answer from cache (20): effect of reasoning_effort=low + compact tool output

| Metric | Baseline | Optimized | Change |
|---|---|---|---|
| Cost per task (USD) | 0.000343 | 0.000296 | -13.9% |
| Prompt tokens | 39251 | 35769 | -8.9% |
| Completion tokens | 2597 | 1688 | -35.0% |
| Latency p50 (ms) | 1258.5 | 1183.3 | -6.0% |
| Latency p95 (ms) | 2308.0 | 2311.0 | +0.1% |
| Correct | 20/20 | 20/20 | +0.0 pts |

## Requests answered from the response cache (10): W01r1, W02r1, W04r1, W06r1, W08r1, W09r1, W10r1, W12r1, W14r1, W16r1

Baseline mean latency 1441.9 ms and $0.000362 per task; optimized 0.4 ms and $0.000000 per task (no model call). Correct: 10/10 vs 10/10.
