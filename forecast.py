"""
Deterministic forecast layer — the numbers the agents debate.

Everything here is plain arithmetic on reported revenue history; no LLM is
involved. The agents receive these figures as inputs and are told to cite
them instead of inventing their own, which keeps the debate anchored to a
reproducible baseline (and lets the groundedness eval trace every figure).

Method — seasonal year-over-year:
    next_quarter = same_quarter_last_year × (1 + latest YoY growth)

This keeps the seasonal shape (Q4 is compared with last Q4, not with Q3) and
assumes the latest growth rate persists one more quarter — a common,
explainable FP&A baseline. The forecast range comes from how wrong this same
method was on the most recent quarters (a backtest), so the band reflects the
company's own forecastability rather than a fixed ±%.
"""

from __future__ import annotations

import math
from typing import Optional

SEASON = 4                     # quarters per year
BACKTEST_QUARTERS = 4          # how many recent quarters to backtest on
MIN_HALF_WIDTH_PCT = 2.0       # never claim a tighter range than ±2%
DEFAULT_HALF_WIDTH_PCT = 3.0   # range used when there's too little history to backtest

REVENUE_DELTAS_PCT = (-6, -3, 0, 3, 6)     # sensitivity rows: revenue vs model base
MARGIN_DELTAS_PP = (-2, -1, 0, 1, 2)       # sensitivity cols: EBITDA margin vs current
SCENARIO_MARGIN_SHIFT_PP = 1.0             # bear/bull margin shift
ROUND_TO = 100_000                         # report dollars to the nearest $0.1M


def _r(v: float) -> int:
    return int(round(v / ROUND_TO) * ROUND_TO)


# ── Core forecast ─────────────────────────────────────────────────────────────
def seasonal_yoy_forecast(history: list[float]) -> Optional[float]:
    """Forecast the quarter after `history[-1]` (history is oldest → newest).

    Needs 5 quarters: the same quarter last year (history[-4]) and the latest
    YoY growth (history[-1] / history[-5]).
    """
    if len(history) < SEASON + 1 or history[-SEASON - 1] <= 0:
        return None
    growth = history[-1] / history[-SEASON - 1]
    return history[-SEASON] * growth


def backtest(history: list[float], quarters: int = BACKTEST_QUARTERS) -> list[float]:
    """Percentage errors ((forecast - actual) / actual × 100) of the seasonal
    method on the most recent `quarters` quarters, each forecast made using
    only the data available before that quarter. Oldest first."""
    errors = []
    first = max(SEASON + 1, len(history) - quarters)
    for t in range(first, len(history)):
        predicted = seasonal_yoy_forecast(history[:t])
        actual = history[t]
        if predicted is not None and actual:
            errors.append((predicted - actual) / actual * 100)
    return errors


def forecast_next_quarter(history: list[float]) -> Optional[dict]:
    """Base / low / high revenue forecast for the next quarter, plus the
    diagnostics needed to explain it. Returns None if history is too short."""
    base = seasonal_yoy_forecast(history)
    if base is None:
        return None

    errors = backtest(history)
    if len(errors) >= 2:
        rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
        half_width = max(MIN_HALF_WIDTH_PCT, rmse)
        mape = sum(abs(e) for e in errors) / len(errors)
        bias = sum(errors) / len(errors)
    else:
        half_width, mape, bias = DEFAULT_HALF_WIDTH_PCT, None, None

    growth_pct = (history[-1] / history[-SEASON - 1] - 1) * 100
    return {
        "method": "seasonal_yoy",
        "base": _r(base),
        "low": _r(base * (1 - half_width / 100)),
        "high": _r(base * (1 + half_width / 100)),
        "half_width_pct": round(half_width, 2),
        "same_quarter_last_year": history[-SEASON],
        "growth_applied_pct": round(growth_pct, 2),
        "backtest_quarters": len(errors),
        "backtest_mape_pct": None if mape is None else round(mape, 2),
        "backtest_bias_pct": None if bias is None else round(bias, 2),
    }


def trend_fallback_forecast(current_revenue: float, yoy_growth_pct: float) -> dict:
    """Used when only the current quarter and its YoY growth are known (no
    quarterly history): compound the annual growth rate over one quarter.
    Ignores seasonality, so it carries the wider default range."""
    quarterly_growth = (1 + yoy_growth_pct / 100) ** (1 / SEASON) - 1
    base = current_revenue * (1 + quarterly_growth)
    hw = DEFAULT_HALF_WIDTH_PCT
    return {
        "method": "trend_fallback",
        "base": _r(base),
        "low": _r(base * (1 - hw / 100)),
        "high": _r(base * (1 + hw / 100)),
        "half_width_pct": hw,
        "same_quarter_last_year": None,
        "growth_applied_pct": round(quarterly_growth * 100, 2),
        "backtest_quarters": 0,
        "backtest_mape_pct": None,
        "backtest_bias_pct": None,
    }


# ── EBITDA scenarios & sensitivity ────────────────────────────────────────────
def ebitda_scenarios(fc: dict, margin_pct: float) -> dict:
    """Bear / base / bull: revenue at the low / base / high end of the model
    range, with EBITDA margin shifted −1pp / 0 / +1pp from the current quarter."""
    out = {}
    for name, rev_key, shift in (
        ("bear", "low", -SCENARIO_MARGIN_SHIFT_PP),
        ("base", "base", 0.0),
        ("bull", "high", SCENARIO_MARGIN_SHIFT_PP),
    ):
        margin = margin_pct + shift
        revenue = fc[rev_key]
        out[name] = {
            "revenue": revenue,
            "ebitda_margin_pct": round(margin, 2),
            "ebitda": _r(revenue * margin / 100),
        }
    return out


def sensitivity_grid(base_revenue: float, margin_pct: float) -> dict:
    """EBITDA ($) for each combination of revenue vs model base (rows) and
    EBITDA margin vs current (cols)."""
    margins = [round(margin_pct + d, 2) for d in MARGIN_DELTAS_PP]
    rows = []
    for d in REVENUE_DELTAS_PCT:
        revenue = _r(base_revenue * (1 + d / 100))
        rows.append({
            "revenue_delta_pct": d,
            "revenue": revenue,
            "ebitda": [_r(revenue * m / 100) for m in margins],
        })
    return {"margins_pct": margins, "rows": rows}


# ── Scenario-level entry points ───────────────────────────────────────────────
def build_model_forecast(scenario: dict) -> Optional[dict]:
    """Full forecast package for a scenario dict. Uses `revenue_history`
    (list of {"period", "revenue"}, oldest → newest) when present, otherwise
    falls back to the trend method on the current quarter."""
    fin = scenario.get("financials", {})
    history = [q["revenue"] for q in scenario.get("revenue_history", []) if q.get("revenue")]

    fc = forecast_next_quarter(history)
    if fc is None:
        current = fin.get("revenue_q3_actual")
        growth = fin.get("revenue_growth_yoy")
        if not current or growth is None:
            return None
        fc = trend_fallback_forecast(current, growth)

    margin = fin.get("ebitda_margin")
    if margin:
        fc["ebitda_scenarios"] = ebitda_scenarios(fc, margin)
        fc["sensitivity"] = sensitivity_grid(fc["base"], margin)
    else:
        fc["ebitda_scenarios"] = None
        fc["sensitivity"] = None
    return fc


def get_model_forecast(scenario: dict) -> Optional[dict]:
    """The scenario's precomputed forecast, or one computed on the fly."""
    return scenario.get("model_forecast") or build_model_forecast(scenario)


def guidance_check(fc: dict, fwd: dict) -> Optional[dict]:
    """Compare management's guidance range with the model range. Returns None
    when there's no independent management guidance (e.g. live EDGAR tickers,
    where the guidance range *is* the model range)."""
    low, high = fwd.get("q4_revenue_low"), fwd.get("q4_revenue_high")
    if not low or not high or fwd.get("source") == "model":
        return None
    midpoint = (low + high) / 2
    gap_pct = (midpoint - fc["base"]) / fc["base"] * 100
    if midpoint < fc["low"]:
        position = "below the model range"
    elif midpoint > fc["high"]:
        position = "above the model range"
    else:
        position = "inside the model range"
    return {"midpoint": _r(midpoint), "gap_pct": round(gap_pct, 2), "position": position}


# ── Rendering ─────────────────────────────────────────────────────────────────
def _m(v: float) -> str:
    if abs(v) >= 1_000_000_000:
        return f"${v / 1_000_000_000:,.2f}B"
    return f"${v / 1_000_000:,.1f}M"


def _method_line(fc: dict, next_period: str) -> str:
    if fc["method"] == "seasonal_yoy":
        return (f"Seasonal YoY — same quarter last year ({_m(fc['same_quarter_last_year'])}) "
                f"× (1 + latest YoY growth {fc['growth_applied_pct']:+.2f}%)")
    return (f"Trend fallback — no quarterly history, so current revenue × one quarter of "
            f"compounded YoY growth ({fc['growth_applied_pct']:+.2f}%); ignores seasonality")


def _range_line(fc: dict) -> str:
    if fc["backtest_mape_pct"] is not None:
        return (f"±{fc['half_width_pct']:.1f}% = backtest error of this method on the last "
                f"{fc['backtest_quarters']} quarters (MAPE {fc['backtest_mape_pct']:.1f}%, "
                f"bias {fc['backtest_bias_pct']:+.1f}%)")
    return f"±{fc['half_width_pct']:.1f}% default — too little history to backtest"


def format_forecast_for_prompt(scenario: dict) -> str:
    """Plain-text block injected into every agent prompt."""
    fc = get_model_forecast(scenario)
    if fc is None:
        return "MODEL FORECAST: not available (insufficient revenue data)."

    next_period = scenario.get("next_period", "Next Quarter")
    lines = [
        f"MODEL FORECAST — {next_period} (computed deterministically in code, not by an agent; "
        "cite these figures rather than inventing new ones):",
        f"- Method: {_method_line(fc, next_period)}",
        f"- Revenue: base {_m(fc['base'])} | range {_m(fc['low'])} – {_m(fc['high'])}",
        f"- Range basis: {_range_line(fc)}",
    ]
    check = guidance_check(fc, scenario.get("forward_guidance", {}))
    if check:
        lines.append(
            f"- Management guidance midpoint {_m(check['midpoint'])} is {check['gap_pct']:+.1f}% "
            f"vs model base — {check['position']}"
        )
    sc = fc.get("ebitda_scenarios")
    if sc:
        lines.append("- EBITDA scenarios:")
        for name in ("bear", "base", "bull"):
            s = sc[name]
            lines.append(f"  - {name.title()}: revenue {_m(s['revenue'])} at "
                         f"{s['ebitda_margin_pct']:.1f}% margin → EBITDA {_m(s['ebitda'])}")
    return "\n".join(lines)


def format_forecast_md(scenario: dict) -> str:
    """Markdown for the UI's Forecast & Sensitivity tab."""
    fc = get_model_forecast(scenario)
    if fc is None:
        return "*Model forecast not available — not enough revenue data.*"

    next_period = scenario.get("next_period", "Next Quarter")
    fwd = scenario.get("forward_guidance", {})
    out = [
        f"## 📐 Model Forecast — {next_period}",
        "*Computed in code from reported revenue — the agents debate these numbers, they don't produce them.*",
        "",
        "| | Revenue |",
        "|---|---|",
        f"| Low | {_m(fc['low'])} |",
        f"| **Base** | **{_m(fc['base'])}** |",
        f"| High | {_m(fc['high'])} |",
        "",
        f"**Method:** {_method_line(fc, next_period)}  ",
        f"**Range:** {_range_line(fc)}",
    ]

    check = guidance_check(fc, fwd)
    if check:
        out += ["", f"**Management guidance:** {_m(fwd['q4_revenue_low'])} – {_m(fwd['q4_revenue_high'])} "
                    f"(midpoint {_m(check['midpoint'])}, {check['gap_pct']:+.1f}% vs model base) — "
                    f"**{check['position']}**"]
    elif fwd.get("source") == "model":
        out += ["", "**Management guidance:** not in SEC filings — the guidance range shown elsewhere is this model range."]

    history = scenario.get("revenue_history", [])
    if history:
        out += ["", "### Revenue history", "", "| Quarter | Revenue | YoY |", "|---|---|---|"]
        for i, q in enumerate(history):
            yoy = ""
            if i >= SEASON and history[i - SEASON]["revenue"]:
                yoy = f"{(q['revenue'] / history[i - SEASON]['revenue'] - 1) * 100:+.1f}%"
            out.append(f"| {q['period']} | {_m(q['revenue'])} | {yoy} |")

    sc = fc.get("ebitda_scenarios")
    if sc:
        out += ["", "### EBITDA scenarios", "", "| Scenario | Revenue | EBITDA margin | EBITDA |", "|---|---|---|---|"]
        for name in ("bear", "base", "bull"):
            s = sc[name]
            out.append(f"| {name.title()} | {_m(s['revenue'])} | {s['ebitda_margin_pct']:.1f}% | {_m(s['ebitda'])} |")

    grid = fc.get("sensitivity")
    if grid:
        header = "| Revenue vs base | " + " | ".join(f"{m:.1f}% margin" for m in grid["margins_pct"]) + " |"
        out += ["", "### EBITDA sensitivity — revenue × margin", "", header,
                "|---|" + "---|" * len(grid["margins_pct"])]
        for row in grid["rows"]:
            label = f"{row['revenue_delta_pct']:+d}% ({_m(row['revenue'])})"
            cells = [f"**{_m(v)}**" if row["revenue_delta_pct"] == 0 and j == len(grid["margins_pct"]) // 2
                     else _m(v) for j, v in enumerate(row["ebitda"])]
            out.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def grounding_values(fc: Optional[dict]) -> list[float]:
    """Every dollar figure the forecast exposes, for the groundedness eval."""
    if not fc:
        return []
    values = [fc[k] for k in ("base", "low", "high", "same_quarter_last_year") if fc.get(k)]
    for s in (fc.get("ebitda_scenarios") or {}).values():
        values += [s["revenue"], s["ebitda"]]
    for row in (fc.get("sensitivity") or {}).get("rows", []):
        values += [row["revenue"], *row["ebitda"]]
    return [float(v) for v in values]
