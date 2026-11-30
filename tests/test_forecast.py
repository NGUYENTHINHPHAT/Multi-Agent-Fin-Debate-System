"""Tests for forecast.py — the deterministic numbers the agents debate.

Expected values are worked out by hand in the comments so the arithmetic can
be checked without running the code.
"""
import pytest

from data_loader import SCENARIOS
from evals.checks import find_ungrounded_figures, stress_scenario
from forecast import (
    backtest,
    build_model_forecast,
    ebitda_scenarios,
    forecast_next_quarter,
    format_forecast_for_prompt,
    format_forecast_md,
    guidance_check,
    seasonal_yoy_forecast,
    sensitivity_grid,
)

# Flat 100/quarter for a year, then +10% YoY every quarter.
STEADY = [100, 100, 100, 100, 110, 110, 110, 110]


def test_seasonal_forecast_uses_same_quarter_last_year_times_latest_growth():
    # same quarter last year = history[-4] = 110; latest YoY = 110 / 100
    assert seasonal_yoy_forecast(STEADY) == pytest.approx(121.0)


def test_seasonal_forecast_keeps_seasonality():
    # Q4 is always the big quarter; the forecast for next Q4 must be compared
    # with last Q4, not with the (smaller) latest quarter.
    history = [100, 100, 100, 200, 110, 110, 110]
    # next = history[-4] (the 200 Q4) × (110 / 100)
    assert seasonal_yoy_forecast(history) == pytest.approx(220.0)


def test_seasonal_forecast_needs_five_quarters():
    assert seasonal_yoy_forecast([100, 100, 100, 100]) is None


def test_backtest_is_zero_error_on_a_perfectly_steady_series():
    assert backtest(STEADY) == pytest.approx([0.0, 0.0, 0.0])


def test_backtest_errors_are_hand_computed():
    history = [100, 100, 100, 100, 110, 120]
    # t=5: forecast = history[1] × history[4]/history[0] = 100 × 1.1 = 110
    #      actual 120 → error (110 − 120) / 120 = −8.33%
    assert backtest(history) == pytest.approx([-100 / 12])


def test_forecast_range_never_tighter_than_two_percent():
    fc = forecast_next_quarter([v * 1_000_000 for v in STEADY])
    assert fc["half_width_pct"] == 2.0          # backtest error is 0 → floor applies
    assert fc["base"] == 121_000_000
    assert fc["low"] == pytest.approx(121_000_000 * 0.98, abs=100_000)
    assert fc["high"] == pytest.approx(121_000_000 * 1.02, abs=100_000)
    assert fc["backtest_quarters"] == 3


def test_forecast_uses_default_range_with_too_little_history_to_backtest():
    fc = forecast_next_quarter([100e6, 100e6, 100e6, 100e6, 110e6])
    assert fc["half_width_pct"] == 3.0
    assert fc["backtest_mape_pct"] is None


def test_scenario_without_history_falls_back_to_trend():
    scenario = {"financials": {"revenue_q3_actual": 100_000_000, "revenue_growth_yoy": 21.0,
                               "ebitda_margin": 20.0}}
    fc = build_model_forecast(scenario)
    # one quarter of 21% annual growth: 1.21 ** 0.25 = 1.04881
    assert fc["method"] == "trend_fallback"
    assert fc["base"] == 104_900_000


def test_ebitda_scenarios_shift_revenue_and_margin_together():
    fc = {"low": 90_000_000, "base": 100_000_000, "high": 110_000_000}
    sc = ebitda_scenarios(fc, margin_pct=20.0)
    assert sc["bear"] == {"revenue": 90_000_000, "ebitda_margin_pct": 19.0, "ebitda": 17_100_000}
    assert sc["base"]["ebitda"] == 20_000_000
    assert sc["bull"] == {"revenue": 110_000_000, "ebitda_margin_pct": 21.0, "ebitda": 23_100_000}


def test_sensitivity_grid_center_cell_is_base_case():
    grid = sensitivity_grid(100_000_000, 20.0)
    assert grid["margins_pct"] == [18.0, 19.0, 20.0, 21.0, 22.0]
    center = grid["rows"][2]
    assert center["revenue_delta_pct"] == 0
    assert center["ebitda"][2] == 20_000_000
    # −6% revenue at 18% margin: 94M × 0.18
    assert grid["rows"][0]["ebitda"][0] == 16_900_000


@pytest.mark.parametrize("low,high,position", [
    (99_000_000, 101_000_000, "inside the model range"),
    (80_000_000, 85_000_000, "below the model range"),
    (115_000_000, 120_000_000, "above the model range"),
])
def test_guidance_check_positions(low, high, position):
    fc = {"base": 100_000_000, "low": 98_000_000, "high": 102_000_000}
    check = guidance_check(fc, {"q4_revenue_low": low, "q4_revenue_high": high})
    assert check["position"] == position


def test_guidance_check_skips_model_generated_guidance():
    fc = {"base": 100_000_000, "low": 98_000_000, "high": 102_000_000}
    assert guidance_check(fc, {"source": "model", "q4_revenue_low": 1, "q4_revenue_high": 2}) is None


# ── Wiring into scenarios, prompts and evals ──────────────────────────────────
@pytest.mark.parametrize("key", list(SCENARIOS))
def test_every_demo_scenario_has_a_seasonal_forecast(key):
    scenario = SCENARIOS[key]
    history = scenario["revenue_history"]
    # history must agree with the headline financials it sits next to
    assert history[-1]["revenue"] == scenario["financials"]["revenue_q3_actual"]
    assert history[-5]["revenue"] == scenario["financials"]["revenue_q3_prior_year"]
    fc = scenario["model_forecast"]
    assert fc["method"] == "seasonal_yoy"
    assert fc["low"] < fc["base"] < fc["high"]
    assert fc["sensitivity"] is not None


def test_tcorp_forecast_hand_computed():
    fc = SCENARIOS["TCORP"]["model_forecast"]
    # Q4 2023 $503M × (Q3 2024 $521M / Q3 2023 $487M) = $538.1M
    assert fc["base"] == 538_100_000


@pytest.mark.parametrize("key", list(SCENARIOS))
def test_forecast_prompt_block_is_fully_grounded(key):
    """Every $ figure we hand the agents must pass the groundedness eval —
    otherwise agents citing the model would be flagged as hallucinating."""
    scenario = SCENARIOS[key]
    block = format_forecast_for_prompt(scenario)
    assert "MODEL FORECAST" in block
    assert find_ungrounded_figures(block, scenario) == []


def test_stressed_guidance_falls_below_model_range():
    """The stress variant cuts guidance 15%, but the model is built from
    history, so the forecast block should now tell the Risk Officer that
    guidance sits below the model range."""
    stressed = stress_scenario(SCENARIOS["TCORP"])
    assert "below the model range" in format_forecast_for_prompt(stressed)
    assert "inside the model range" in format_forecast_for_prompt(SCENARIOS["TCORP"])


def test_forecast_markdown_renders_all_sections():
    md = format_forecast_md(SCENARIOS["TCORP"])
    for heading in ("Model Forecast", "Revenue history", "EBITDA scenarios", "EBITDA sensitivity"):
        assert heading in md
