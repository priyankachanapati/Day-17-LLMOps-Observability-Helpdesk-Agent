# Day 17 — AI09 LLMOps: Observability, Cost & Latency + Mini-Project 2

**Date assigned:** 2026-11-29
**Status:** Completed - Pending Review (not submitted)

> Status definitions: see `MASTER_INSTRUCTIONS.md` §7. Use **Submitted** only after the user confirms actual submission.

## 1. Assignment Brief (official parts, unchanged)

**Official project title:** Mini-Project 2: Tool-Using Agent with Evals and Tracing

**Objective:** Deliver a functional helpdesk agent with: MCP tools; an evaluation suite; full observability and tracing;
cost optimization; latency optimization; a performance dashboard.

**Required tools:** Agent + MCP server; Langfuse / LangSmith / OpenTelemetry; evaluation harness.

**Requirements:** 1 Full tracing · 2 Evaluation suite in CI with thresholds · 3 Cost optimization · 4 Latency optimization ·
5 Performance dashboard (mandatory metrics: success rate, cost per task, p95 latency).

| Evaluation criterion | Weight |
|---|---:|
| Agent correctness | 25% |
| Evaluation coverage | 20% |
| Observability | 20% |
| Optimization evidence | 20% |
| Security & documentation | 15% |

Minimum passing score: 75%.

## 2. Learning Objectives

- Trace an LLM agent end to end (LLM calls, MCP tool calls, retrieval) with tokens, cost, latency and status.
- Run an evaluation suite with explicit thresholds in CI that fails on regressions.
- Measure and reduce cost and latency with a baseline, documented pricing and p50/p95.
- Present operational metrics (success rate, cost per task, p95 latency) on a dashboard built from real data.

## 3. Requirements & Constraints

- Build on the existing workspace (Day 15 MCP helpdesk server and agent, Day 12–14 RAG and helpdesk code); do not modify earlier days.
- Python 3.12, uv, pinned dependencies; Groq `openai/gpt-oss-120b` free tier (8k tokens/min, 200k tokens/day).
- No secrets in Git, screenshots or documents; no AI attribution in commits.
- Final deliverable: native Google Doc in the Day 12–16 format, screenshots embedded, evidence mapping, verified links.

## 4. Evaluation Criteria → implementation

| # | Criterion | Where |
|---|---|---|
| E1 | Agent correctness (25%) | live eval run 1, benchmark correctness, `helpdesk_agent/` |
| E2 | Evaluation coverage (20%) | `data/eval_scenarios.json` (29, 7 categories), `evals/`, CI |
| E3 | Observability (20%) | `helpdesk_agent/telemetry.py`, Phoenix screenshots 20–24 |
| E4 | Optimization evidence (20%) | `perf/`, `results/perf/benchmark-2/` |
| E5 | Security & documentation (15%) | security scenarios, adversarial runs, README, `docs/thresholds.md`, Google Doc |

## 5. Task Checklist

- [x] Inspect workspace, reuse Day 15 server/agent (verified copy, 62 files)
- [x] Tracing: agent, LLM, MCP client/server, retrieval spans; tokens, cost, latency, status; Phoenix + JSONL
- [x] 29-scenario eval suite, checks, pre-registered thresholds, gate; CI workflow; deliberate regression shown red
- [x] Official live eval run (frozen, SHA-256)
- [x] Optimizations (reasoning effort, compact tool output, KB cache, response cache) + paced benchmark (frozen)
- [x] Dashboard from saved data
- [x] Evidence screenshots, README, final verification
- [x] Private GitHub repo, commits pushed, CI green
- [x] Google Doc

## 6. Dependencies & Missing Information

| Item | Type | Resolution |
|---|---|---|
| Repo name / approval | Decision | RESOLVED: new private repo `Day-17-LLMOps-Observability-Helpdesk-Agent`, pushes approved |
| Tracing backend | Decision | RESOLVED: Arize Phoenix, local (no Docker on this Mac; no account needed) |
| Screenshots | Decision | RESOLVED: captured by Claude Code (dedicated Terminal window / headless browser) |
| Groq daily quota | Dependency | RESOLVED: benchmark resumed automatically as the rolling 24 h quota freed (user chose to wait) |

## 7. Deliverables

| Deliverable | Location |
|---|---|
| Code, tests, results | `Day-17/01-Code/day17-llmops-helpdesk/` |
| Evidence | `Day-17/03-Evidence/` (index: `evidence-index.md`) |
| CI | `Day-17/.github/workflows/eval-ci.yml` |
| Google Doc | https://docs.google.com/document/d/1dyBFvdNYuS3SeTPB_tOkwuJIe7-R_t94cRq7XCNq1JM/edit |
