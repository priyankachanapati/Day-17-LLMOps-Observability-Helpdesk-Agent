# Day 17 – Evidence index

Screenshots were captured by Claude Code. Terminal shots come from a dedicated Terminal tab (`screencapture -l <window>`),
cropped only to remove the tab bar and empty background. Browser shots come from headless Chromium (Playwright), and
code shots are real source lines rendered with Pygments. Nothing was edited. Terminal shots have a `.txt` companion with
the exact output. **Live** = the command ran at capture time; **saved** = stored results displayed or re-scored, with
no model call. Paths are relative to `Day-17/`; code paths are relative to `01-Code/day17-llmops-helpdesk/`.

## Requirement mapping

| Requirement | Implementation | Validation | Evidence | Status |
|---|---|---|---|---|
| Agent + MCP server | `helpdesk_agent/agent.py`, `runtime.py`, `server.py`; Day 15 server/agent in `vendor/day15/` (62 files, SHA-256) | `scripts/mcp_tools_demo.py`; live agent run; eval suite | 02, 05, 06, 07 | Completed |
| 1. Full tracing | `helpdesk_agent/telemetry.py`, `models.py`, `mcp_tools.py`, `server.py`, `agent.py` | trace completeness 100% (CI + live); `tests/test_agent_tracing_mcp.py`; Phoenix cost = our cost | 03, 04, 20–24 | Completed |
| 2. Eval suite in CI with thresholds | `data/eval_scenarios.json`, `evals/`, `.github/workflows/eval-ci.yml` | CI green on main; deliberate regression red; live run 28/29 | 10, 11, 13, 14, 15 | Completed (F01 checker false negative disclosed) |
| 3. Cost optimisation | `helpdesk_agent/config.py`, `mcp_tools.py`, `agent.py`, `perf/` | paired benchmark-2 (frozen) | 30, 31, 32 | Completed |
| 4. Latency optimisation | same + `perf/stats.py` | paired benchmark-2, unthrottled, p50/p95 | 32 | Completed |
| 5. Performance dashboard | `dashboard/build_dashboard.py` | `tests/test_dashboard_and_analysis.py` | 40 | Completed |
| Validation | `scripts/final_verification.sh` | all checks | 12, 16 | Completed |

## File list

| File | Shows | Live / saved |
|---|---|---|
| 00-architecture-diagram.png | Architecture: processes, spans, Phoenix, saved runs, CI, dashboard | diagram (`docs/architecture.html`) |
| 01-project-structure.png | Project tree (`scripts/project_tree.py`) | live |
| 02-code-mcp-server-tools-registration-day15.png | Day 15 FastMCP tool registration (reused unchanged) | source code |
| 03-code-mcp-server-tracing.png | Server span per tools/call with propagated parent, RETRIEVER span | source code |
| 04-code-mcp-client-tool-span-propagation.png | Client TOOL span, traceparent in MCP `_meta`, caches | source code |
| 05-mcp-tool-registration-and-invocation.png | tools/list per token; direct invocations with trace trees (no LLM) | live |
| 06-code-agent-root-span-and-response-cache.png | AGENT root span, totals, response cache | source code |
| 07-agent-live-execution.png | Agent answering development questions (real model), tokens, cost, latency, trace ids | live, real model |
| 10-eval-suite-deterministic-ci-mode.png | CI-mode suite: 29 reference + 5 adversarial, all 100% | live |
| 11-eval-live-run-1-report-saved.png | SHA-256 check + official live run 1 report (28/29) | saved |
| 12-pytest-offline-suite.png | pytest + ruff | live |
| 13-ci-gate-local.png | Threshold gate with frozen live run and benchmark | live |
| 14-ci-github-main-green.png | GitHub Actions run on main, all steps green | live (gh) |
| 15-ci-github-deliberate-regression-red.png | Regression branch run red with broken thresholds named | live (gh) |
| 16-final-verification.png | `scripts/final_verification.sh` | live |
| 20-phoenix-traces-live-eval-run.png | Phoenix traces of live run 1 | Phoenix UI (saved traces) |
| 21-phoenix-trace-tree-ts03.png | Trace tree TS03: agent, LLM, client/server tool, retrieval spans | Phoenix UI |
| 22-phoenix-llm-span-tokens-cost.png | LLM span attributes: model, tokens, cost, latency | Phoenix UI |
| 23-phoenix-retrieval-span-documents.png | RETRIEVER span documents and scores | Phoenix UI |
| 24-phoenix-mcp-server-span-propagated.png | MCP server span with trace_context_received = true | Phoenix UI |
| 30-benchmark-baseline-measurements.png | benchmark-2 baseline requests | saved |
| 31-benchmark-optimized-measurements.png | benchmark-2 optimized requests | saved |
| 32-benchmark-comparison.png | Baseline vs optimized comparison (re-analysed) | saved, re-analysed |
| 40-performance-dashboard.png | Performance dashboard | live render of saved results |

Capture notes: the first attempts at 05, 11 and 15 were retaken. In 05 the tab bar was visible and the command line
was cut off; in 11, `shasum -c` was run from the wrong folder (a command error, not a hash failure); in 15 the output
overflowed the window. Each retake shows a fresh run of the same command. 13 was retaken because the first capture printed
a literal `exit=0` (the capture helper expanded `$?` too early), which did not reflect the gate's real exit status; the
retake prints its line only when the gate exits 0. 01 was retaken to leave out git-ignored local files and fit the window.
