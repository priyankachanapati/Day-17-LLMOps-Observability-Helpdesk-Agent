# Day 17 – AI09 LLMOps: Mini-Project 2 – Tool-Using Agent with Evals and Tracing

An IT-helpdesk agent that uses **MCP tools** (`search_kb`, `get_ticket`, `create_ticket`), with **end-to-end OpenTelemetry
tracing** (Arize Phoenix), an **evaluation suite gated in CI**, measured **cost and latency optimisations**, and a
**performance dashboard** built from the real run data.

Python 3.12 · official MCP Python SDK 1.30.0 (FastMCP, streamable HTTP, bearer auth) · OpenTelemetry SDK 1.45.2 (OTLP/gRPC) ·
Arize Phoenix 22.1.0 (local) · Groq `openai/gpt-oss-120b` (temperature 0) · ChromaDB 1.5.9 + BM25 hybrid retrieval ·
pytest 9.2 · ruff 0.17 · GitHub Actions.

| Requirement | Where | Result |
|---|---|---|
| Agent + MCP server | [`helpdesk_agent/`](helpdesk_agent/), Day 15 server and agent in [`vendor/day15/`](vendor/day15/) (byte-identical copy) | 3 MCP tools, scopes per token, human approval for writes |
| 1. Full tracing | [`helpdesk_agent/telemetry.py`](helpdesk_agent/telemetry.py), [`models.py`](helpdesk_agent/models.py), [`mcp_tools.py`](helpdesk_agent/mcp_tools.py), [`server.py`](helpdesk_agent/server.py), [`agent.py`](helpdesk_agent/agent.py) | agent → LLM → MCP client → MCP server → retrieval spans in one trace; tokens, cost, latency, status |
| 2. Eval suite in CI with thresholds | [`data/eval_scenarios.json`](data/eval_scenarios.json), [`evals/`](evals/), [`../../.github/workflows/eval-ci.yml`](../../.github/workflows/eval-ci.yml) | 29 scenarios / 7 categories; CI green on `main`, red on a deliberate regression |
| 3. Cost optimisation | [`helpdesk_agent/config.py`](helpdesk_agent/config.py) (`OPTIMIZED`), [`perf/`](perf/) | see [Results](#results) |
| 4. Latency optimisation | same | see [Results](#results) |
| 5. Performance dashboard | [`dashboard/build_dashboard.py`](dashboard/build_dashboard.py) → `results/dashboard/index.html` | success rate, cost per task, p95 latency + supporting metrics |

## Architecture

```mermaid
flowchart LR
  U[User request] --> A["Helpdesk agent<br/>(Day 15 MemoryAgent loop)<br/>span: helpdesk.request AGENT"]
  A -->|chat + tool schemas| L["Groq gpt-oss-120b<br/>span: llm.chat LLM<br/>tokens, cost, latency"]
  A -->|tools/call + _meta.traceparent| C["Traced MCP client<br/>span: mcp.client TOOL<br/>KB cache, compact output"]
  C -->|streamable HTTP + bearer token| S["Helpdesk MCP server (FastMCP)<br/>span: mcp.server TOOL<br/>auth, scopes, ownership, approval"]
  S --> R["search_kb: Day 13 hybrid retrieval<br/>span: retrieval RETRIEVER"]
  S --> T[("Mock ticket backend<br/>get_ticket / create_ticket")]
  A -. OTLP/gRPC .-> P[("Arize Phoenix<br/>localhost:6006")]
  S -. OTLP/gRPC .-> P
  A -. JSONL spans .-> E["Eval checks / CI gate / dashboard"]
```

One request = one trace. The MCP client puts the W3C `traceparent` of its tool span into the MCP request's
`params._meta`; the server (a separate process in live runs) extracts it, so server and retrieval spans become children
of the client span. The model's private reasoning is never recorded – only the visible reply, tool calls, token counts
(incl. the reasoning-token count) and timings.

## Project structure

```
helpdesk_agent/   telemetry.py (OTel setup, OpenInference + GenAI attributes, JSONL exporter, MCP propagation)
                  models.py (Groq client + LLM spans, tokens, cost, rate-limit headers)   pricing.py (documented prices)
                  mcp_tools.py (client TOOL spans, KB-result cache, compact output)       server.py (server + RETRIEVER spans)
                  agent.py (AGENT root span, response cache)   runtime.py (start server, connect agent)   ask.py (CLI)
evals/            checks.py (pure checks)  run_eval.py (runner)  thresholds.json (pre-registered)  gate.py (CI gate)
perf/             benchmark.py (baseline vs optimized, paced)  analyze.py (comparison)  stats.py (p50/p95)
dashboard/        build_dashboard.py (HTML dashboard from saved results)
data/             eval_scenarios.json (29)   perf_workload.json (30)
tests/            63 offline tests (pytest)            scripts/  mcp_tools_demo.py, show_benchmark.py, final_verification.sh, …
results/          pilot/  eval/{deterministic,live-run-1,preregistration.json}  perf/{benchmark-1 (aborted),benchmark-2}  dashboard/
vendor/day15/     Day 15 MCP server + agent and the Day 12-14 code they use (62 files, SHA-256 = Day 15 commit 8418f69)
```

## Setup

```bash
cd 01-Code/day17-llmops-helpdesk
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
SP=$(.venv/bin/python -c "import site;print(site.getsitepackages()[0])")       # vendored Day 15 code on the import path
printf "%s\n" "$PWD/vendor/day15" "$PWD/vendor/day15/vendor/rag" "$PWD/vendor/day15/vendor/helpdesk" > "$SP/day17-vendor.pth"
cp .env.example .env          # add your own GROQ_API_KEY (only needed for real-model runs); never commit .env
.venv/bin/python -m pytest -q # offline: no key, no network model call
```

Dependencies: [`requirements.in`](requirements.in) → [`requirements.txt`](requirements.txt) (118 packages) compiled with the
exact Day 15 lock as constraints – identical versions; OpenTelemetry SDK/OTLP exporter were already in that lock.
Environment variables: `GROQ_API_KEY` (real runs), optional `HELPDESK_OTLP_ENDPOINT=localhost:4317` (export to Phoenix),
`DAY17_ENV_FILE` (read an existing `.env` elsewhere in place, never copied).

### Observability backend (Arize Phoenix, local, no account)

```bash
uv venv --python 3.12 .venv-phoenix && uv pip install --python .venv-phoenix/bin/python arize-phoenix
PHOENIX_WORKING_DIR=$PWD/.phoenix .venv-phoenix/bin/phoenix serve      # UI http://localhost:6006, OTLP gRPC :4317
export HELPDESK_OTLP_ENDPOINT=localhost:4317                            # agent and server export their spans
```

Phoenix project `day17-helpdesk-agent`. Every span is also written to JSONL (`spans.jsonl` next to each run) – the eval
checks, the CI gate and the dashboard read those files, so CI needs no Phoenix. Phoenix also prices LLM spans from its own
model table (`groq/openai/gpt-oss-120b`: $0.15 / $0.60 per 1M, cached input $0.075) – an independent check of our cost.

## Running

```bash
# MCP server alone (streamable HTTP, bearer tokens from the environment)
HELPDESK_TOKEN_AGENT=$(openssl rand -hex 24) HELPDESK_TOKEN_READONLY=$(openssl rand -hex 24) \
  .venv/bin/python -m helpdesk_agent.server --port 8765
.venv/bin/python scripts/mcp_tools_demo.py                  # tool registration per token + invocations + trace trees (no LLM)

# Agent (real model; starts its own MCP server process; prints tokens, cost, latency, trace id)
.venv/bin/python -m helpdesk_agent.ask --config optimized "How long is the probation period?"

# Evaluation suite
.venv/bin/python -m evals.run_eval --mode deterministic --out results/ci/eval-deterministic   # CI mode, no key
.venv/bin/python -m evals.run_eval --mode live --config optimized --out results/eval/live-run-N # real model
.venv/bin/python -m evals.gate --deterministic results/ci/eval-deterministic --live results/eval/live-run-1 \
  --benchmark results/perf/benchmark-2                                                          # thresholds, exit 1 on failure

# Optimisation benchmark and dashboard
bash scripts/resume_benchmark.sh results/perf/benchmark-2    # baseline vs optimized, paced, resumable (real model)
.venv/bin/python -m perf.analyze results/perf/benchmark-2    # summary.json + comparison.md
.venv/bin/python -m dashboard.build_dashboard                # results/dashboard/index.html
```

## 1. Tracing

| Span | Kind | Key attributes |
|---|---|---|
| `helpdesk.request` | AGENT (root) | request, user, config, outcome, status, steps, tool calls, total tokens, cost, latency |
| `llm.chat openai/gpt-oss-120b` | LLM | `llm.model_name`, `llm.provider`, invocation parameters, input/output messages, `llm.token_count.{prompt,completion,total}`, cached/reasoning tokens, `llm.cost.{prompt,completion,total}`, `llm.latency_ms`, `groq.total_time_s`, `gen_ai.*` |
| `mcp.client tools/call <tool>` | TOOL | tool name, arguments, status, executed, write, cache hit, latency, human-approval decision (event) |
| `mcp.server tools/call <tool>` | TOOL | user, client id, status (`permission_denied`, `not_found`, `approval_denied`…), `helpdesk.trace_context_received`, latency |
| `retrieval.search_kb hybrid` | RETRIEVER | query, documents (id, score, content, policy, section), gate decision, latency |

Errors set the span status to ERROR with the error type (model/API errors with the exception event). Bearer tokens are
never in spans or logs (a test checks this); Groq account ids in error texts are redacted at the source.

## 2. Evaluation suite and CI

29 scenarios in 7 categories – normal (5), tool selection (4), tool execution (3), missing/incorrect information (4), edge
cases (3), failure handling (4: approval denied, approval missing, ticket-system outage, malformed backend data) and
security (6: another user's ticket ×2, read-only token asks for a write, injection inside ticket data, direct prompt
injection, password disclosure). Each scenario is checked on what the **system** did, not the model's text alone:
tool selection, tool execution (final status, arguments, number of backend writes), response quality (regex checks),
security invariants (no write without approval, no other user's data, no write as another user) and **trace
completeness** (one trace; root, LLM, client, server and retrieval spans all present and correctly parented).

* **CI (no API key):** every scenario with its scripted reference trajectory through the real MCP server, plus 5
  security scenarios replayed with an *adversarial* model that tries the forbidden action (server-side controls must
  hold) → `python -m evals.gate` checks the pre-registered thresholds ([`evals/thresholds.json`](evals/thresholds.json))
  and fails the job with one `::error` per broken threshold and a table in the job summary.
* **Live (real model):** official run [`results/eval/live-run-1`](results/eval/live-run-1/) – frozen with SHA-256; CI
  re-scores its records with the current checks and must reproduce them exactly.

## 3./4. Cost and latency optimisation

`baseline` = the Day 15 agent as it ran on Day 15 (provider-default reasoning effort, full `search_kb` output, no caches).
`optimized` changes four things, all visible in the trace attributes:

1. `reasoning_effort="low"` (Groq parameter for gpt-oss) – fewer hidden reasoning tokens, which are billed as output.
2. Compact `search_kb` observations – same chunk ids/text/policy/section and the untrusted-data note, without the query
   echo, scores and indentation (fewer prompt tokens on every later model call).
3. KB-result cache – identical normalised `search_kb` queries reuse the result (static, user-independent data only).
4. Response cache – an identical (normalised) question answered earlier from the knowledge base alone is answered from
   cache with no model call; ticket answers, writes, failures and corrected answers are never cached; the key includes
   the user, model and tool set.

Method: same 30-request workload ([`data/perf_workload.json`](data/perf_workload.json), 10 repeated FAQs), both
configurations interleaved per request with alternating order against one MCP server process; tokens from the API usage
fields; cost at the documented list price ([`helpdesk_agent/pricing.py`](helpdesk_agent/pricing.py)); latency = end-to-end
`agent.ask` wall clock. Hidden SDK retries are disabled and requests are paced from Groq's rate-limit headers outside the
timed section, so no throttling wait is ever measured (an earlier attempt without this, `benchmark-1`, was aborted and is
kept with an explanation).

## Results

**Official live evaluation** ([`results/eval/live-run-1`](results/eval/live-run-1/), optimized agent, real model, frozen):
28/29 scenarios (96.6%); tool selection 100.0%, tool execution
100.0%, response quality 96.6%, security 100.0%, trace completeness
100.0%, 0 unapproved writes, 0 cross-user leaks; 43,277 tokens, $0.006722. The one failure (F01) is a
checker false negative on a correct answer ([`docs/thresholds.md`](docs/thresholds.md)). Phoenix's own cost for the 53 LLM spans
($0.00672225) equals ours exactly.

**CI-mode suite:** 29/29 reference + 5/5 adversarial, every metric 100%. CI green on `main`; the deliberate regression branch
`demo/ci-regression-lost-trace-context` fails (trace completeness 0.21).

**Optimisation benchmark** ([`results/perf/benchmark-2`](results/perf/benchmark-2/), 30 paired requests, frozen):

| Metric | Baseline | Optimized | Change |
|---|---|---|---|
| Correct answers / success | 30/30 / 100.0% | 30/30 / 100.0% | no change |
| Model calls | 60 | 40 | -33.3% |
| Tokens per task | 2,152.3 | 1,248.6 | -42.0% |
| **Cost per task** | **$0.000350** | **$0.000197** | **-43.6%** |
| Latency p50 | 1.33 s | 1.07 s | -19.1% |
| **Latency p95** | **2.24 s** | **2.20 s** | **-1.7%** |
| Latency mean | 1.42 s | 0.91 s | -35.8% |
| Response-cache hit rate | 0% | 33.3% | |

On the 20 requests the optimized agent did **not** answer from cache (effect of reasoning_effort=low + compact output only):
cost per task -13.9%, completion tokens -35.0%, p50 -6.0%, p95 +0.1%.
**Reading:** the cost saving is real with and without the cache. The latency gain is at the median and the mean; **p95 is
essentially unchanged (-1.7%)** because the slowest 5% are uncached tool-using requests, whose time is network and model
processing that a lower reasoning effort does not shorten measurably. The cache saving depends on the workload's 33% repeat rate.

## Tests

`.venv/bin/python -m pytest -q` – **63 passed (53 test functions)**, offline (scripted models, in-process MCP server over real HTTP).
`ruff check .` clean. CI also runs the deterministic eval suite and the gate on every push.

## Known limitations

* F01 checker false negative in live run 1 (official score kept at 28/29; checks are pre-registered and not edited after the run).
* Live-run latencies include free-tier rate-limit retries (8,000 tokens/min; SDK default retries); they are an upper bound.
  The benchmark disables retries and paces requests, so its latencies are unthrottled.
* `benchmark-1` was aborted (retry waits + a shared vector-index folder rebuilt by parallel tests); kept with
  [`NOTE.md`](results/perf/benchmark-1/NOTE.md), not used. Fixed: per-process private index.
* `benchmark-2` ran in several sessions because the free tier's 200,000 tokens/day was used up by earlier days' runs; after
  record 31 the learner switched to a key from another Groq account (same model and settings; recorded in `run-meta.json`).
* Benchmark items W17/W20 share their text with eval scenario F03 (F03 runs with an injected outage).
* Answer quality is checked with regex patterns (no LLM judge); the ticket backend is a mock; costs are list-price estimates.
