---
title: Multi-Agent Finance Debate System
emoji: 🏦
colorFrom: purple
colorTo: green
sdk: gradio
sdk_version: 6.14.0
python_version: '3.13'
app_file: app.py
pinned: true
license: mit
short_description: LangGraph multi-agent financial debate system
tags:
  - finance
  - langgraph
  - multi-agent
  - llm
  - portfolio
---

# 🏦 Multi-Agent Finance Debate System

**🚀 [Live Demo](https://huggingface.co/spaces/PhatNguyen39/Multi-Agent-Fin-Debate-System)**

A **LangGraph multi-agent system** where four AI agents debate a quarterly revenue forecast and produce a board-ready CFO recommendation. The forecast itself is computed deterministically in code from reported revenue (seasonal model, backtested range, EBITDA scenarios and sensitivity table); the agents argue about those numbers rather than inventing their own.

## Architecture

```
Q3 Scenario Input
       │
       ▼
┌─────────────────┐    Phase 1: Independent Analysis
│ Revenue Analyst │ ──► Defends revenue projections with NRR, pipeline data
└────────┬────────┘
         │
         ▼
┌─────────────────┐    Phase 2: Adversarial Cross-Examination  
│  Cost Analyst   │ ──► Challenges assumptions, flags margin compression
└────────┬────────┘
         │ (Revenue Analyst rebuts)
         ▼
┌─────────────────┐    Phase 3: Risk Escalation Audit
│  Risk Officer   │ ──► Scores risks, decides ESCALATE: YES/NO
└────────┬────────┘
         │
         ▼
┌─────────────────┐    Phase 4: Board Synthesis
│      CFO        │ ──► Structured recommendation: MAINTAIN/RAISE/LOWER
└─────────────────┘
```

## Model Forecast (deterministic, no LLM)

Before any agent runs, [`forecast.py`](forecast.py) builds the next-quarter
baseline from the company's quarterly revenue history:

| Piece | How it's computed |
|-------|-------------------|
| **Base forecast** | Seasonal YoY: same quarter last year × (1 + latest YoY growth). Next Q4 is compared with last Q4, not with Q3. |
| **Range** | ± the method's own backtest error (RMSE of % errors on the last 4 quarters, floor ±2%), so the band reflects how forecastable this company actually is. MAPE and bias are reported too. |
| **Guidance check** | Management guidance midpoint vs model base: inside / below / above the model range. |
| **EBITDA scenarios** | Bear / base / bull = low / base / high revenue at current EBITDA margin −1pp / 0 / +1pp. |
| **Sensitivity table** | EBITDA for revenue −6%…+6% vs base × margin −2pp…+2pp. |

Every agent prompt (Revenue Analyst, Cost Analyst, Risk Officer, CFO) gets
this block and is told to cite it; the CFO must explain any recommended range
outside the model range. The UI shows it in the **📐 Forecast & Sensitivity**
tab as soon as a scenario is picked — no API key needed.

Example (TechCorp demo scenario): Q4 2023 $503.0M × (1 + 6.98%) = **$538.1M
base**, range $527.4M–$548.9M (backtest MAPE 1.6%); management guidance
midpoint $537.5M sits inside the model range. In the stress-test variant
(guidance cut 15%) the same block tells the Risk Officer guidance is now
*below* the model range.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Agent Framework | [LangGraph](https://github.com/langchain-ai/langgraph) |
| LLM | Anthropic Claude (claude-haiku-4-5) |
| Forecasting | Deterministic Python (`forecast.py`) — no LLM |
| UI | [Gradio](https://gradio.app) |
| State Management | LangGraph `TypedDict` with `Annotated` reducers |
| Data | SEC EDGAR API (free) + synthetic composites |

## Available Scenarios

| Scenario | Sector | Key Tension |
|----------|--------|-------------|
| TechCorp Inc. (SaaS) | Enterprise Software | Growth vs. macro headwinds |
| ManufactureCo Holdings | Industrial | Margin compression vs. backlog strength |
| PropTrust REIT | Commercial Real Estate | Office vacancy vs. industrial opportunity |

## Real Data Integration

For a live ticker, [`data_loader.py`](data_loader.py) rebuilds a clean
quarterly series from SEC EDGAR XBRL facts:

- **Q4 is derived** as annual (10-K) minus the 9-month year-to-date figure —
  there is no Q4 10-Q, so without this every "same quarter last year"
  comparison would be off by one.
- **Cash-flow items are year-to-date** in filings, so D&A, operating cash flow
  and capex are differenced (Q3 = 9M − 6M) to line up with the quarter's
  revenue before computing EBITDA and free cash flow.
- **Restatements win:** when a period is reported twice, the latest filing is used.
- SEC filings carry no management guidance, so for live tickers the guidance
  range *is* the model forecast range (labelled as such in the UI) — no
  invented targets.

```python
# SEC EDGAR — Free, no API key
import httpx
CIK = "0001108524"  # Any public company CIK
url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{CIK}.json"
resp = httpx.get(url, headers={"User-Agent": "your-app your@email.com"})
facts = resp.json()
# Contains all GAAP metrics from 10-Q/10-K filings going back 10+ years
```

## Local Setup

```bash
git clone https://huggingface.co/spaces/PhatNguyen39/Multi-Agent-Fin-Debate-System
cd Multi-Agent-Fin-Debate-System
pip install -r requirements.txt

# Set your Anthropic API key
export ANTHROPIC_API_KEY=sk-ant-...

python app.py
# → http://localhost:7860
```

## Testing & Evaluation

In our unit tests, we mock the LLM calls to verify that data flows cleanly
through the state graph, flags propagate correctly, and edge cases—like
handling real estate FFO vs. traditional SaaS NRR—don't throw runtime
exceptions.

### Unit tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

`tests/conftest.py` patches `agents.get_llm` with a `FakeLLM` that returns
scripted responses keyed off which agent's system prompt is asking, so the
whole 5-node LangGraph pipeline (`agents.py`) runs deterministically without
touching the network.

`smoke_test.py` (repo root) is a separate, manual script — not part of
pytest — that runs one full debate against the *real* API, useful for
eyeballing output after a prompt change:
```bash
export ANTHROPIC_API_KEY=sk-ant-...
python smoke_test.py
```

### Evals

For our live evaluation pipeline, we run scenarios through the API to grade
three core dimensions:

**Format Compliance:** Hard checks to ensure the CFO agent always outputs
required executive sections and definitive guidance.

**Financial Groundedness:** Soft checks that audit cited dollar figures
against source data to catch invented metrics or hallucinations.

**Risk Calibration:** Stress-testing variants (e.g., inflating OpEx or
compressing guidance) to confirm the Risk Officer agent scales its
escalation rate with scenario severity.

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python -m evals.run_evals --stress --repeats 2
```

Results are written to `evals/results/*.json` (gitignored — local run
artifacts, not fixtures, since output is stochastic). The check functions
themselves (`evals/checks.py`) are pure and have no API dependency, so
they're covered by `tests/test_eval_checks.py` and run in CI even though the
end-to-end eval run doesn't.

### Results

Our engineering pipeline enforces a 100% pass rate on unit and regression
tests, preventing schema crashes across diverse business models (e.g., tech
SaaS vs. REITs).

On the live model evaluation side — most recent run: 3 scenarios ×
baseline + stress × 2 repeats, 12 debates total (`evals/run_evals.py
--stress --repeats 2`):

- **Format compliance: 12/12 (100%)** — every CFO output hit all five
  required sections and a MAINTAIN/RAISE/LOWER call.
- **Risk calibration: baseline scenarios escalated 1/6 (17%) vs. stressed
  scenarios 6/6 (100%)** — the Risk Officer's escalation decision tracks
  scenario severity instead of firing on every run. This took a fix: an
  earlier version of `RO_SYSTEM` gave the model no concrete escalation
  threshold, so both baseline and stress escalated 100% of the time —
  "risks exist" was enough to trigger it, and every scenario has some
  routine risk by design. `RO_SYSTEM` now requires an IMPACT 4-5 /
  LIKELIHOOD Medium-High risk (or an indefensible guidance range) before
  escalating.
- **Groundedness: ~9 flagged dollar figures per debate on average**,
  cross-checked against source scenario data (down from ~20/debate before
  two false-positive classes — dropped-suffix repeat mentions and
  legitimate two-figure arithmetic — were fixed in `evals/checks.py`).
  This is a heuristic, not a hallucination count: it can still flag a
  correct number the model derived from real data, so treat flagged
  figures as worth a human glance, not a pass/fail verdict.

LLM output is stochastic, so these are point-in-time numbers from one run
(`evals/results/*.json`, gitignored — not committed fixtures) rather than a
guarantee. Re-run the command above to reproduce or refresh them.

## Design Patterns Demonstrated

- **Supervisor-less multi-agent pipeline** — each agent has a single responsibility
- **Adversarial debate architecture** — structured disagreement surfaced via CA cross-examination
- **Escalation routing** — Risk Officer acts as a conditional router
- **Structured LLM output** — CFO uses strict format templates for board-ready output
- **State accumulation** — LangGraph `Annotated[List, operator.add]` for message history

---
