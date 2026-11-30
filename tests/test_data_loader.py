"""Tests for data_loader.py — pre-built scenarios and the EDGAR scenario builder.

These are pure/data tests: no network calls (fetch_real_scenario/fetch_edgar_facts
are intentionally not exercised here — they need the real SEC EDGAR API).
"""
from data_loader import (
    SCENARIOS,
    _collect_entries,
    _quarter_value,
    _quarterly_series,
    build_edgar_scenario,
    get_scenario_by_ticker,
)

REQUIRED_TOP_LEVEL_KEYS = {
    "company", "period", "next_period", "context", "data_source",
    "financials", "forward_guidance", "macro_context", "risks", "opportunities",
}


def test_scenarios_has_the_three_expected_tickers():
    assert set(SCENARIOS.keys()) == {"TCORP", "MFGCO", "REIT1"}


def test_every_scenario_has_required_top_level_shape():
    for ticker, scenario in SCENARIOS.items():
        missing = REQUIRED_TOP_LEVEL_KEYS - scenario.keys()
        assert not missing, f"{ticker} is missing keys: {missing}"
        assert isinstance(scenario["risks"], list) and scenario["risks"]
        assert isinstance(scenario["opportunities"], list) and scenario["opportunities"]


def test_get_scenario_by_ticker_is_case_insensitive():
    assert get_scenario_by_ticker("tcorp") == SCENARIOS["TCORP"]
    assert get_scenario_by_ticker("TCORP") == SCENARIOS["TCORP"]


def test_get_scenario_by_ticker_unknown_returns_none():
    assert get_scenario_by_ticker("NOPE") is None


def _unit(start: str, end: str, val: int, form: str = "10-Q", fp: str = "Q3", filed: str = "2024-11-01"):
    return {"form": form, "start": start, "end": end, "val": val, "fp": fp, "filed": filed}


def _fake_edgar_facts():
    # Fiscal year = calendar year. Q1–Q3 come from 10-Qs as 3-month values;
    # Q4 2023 only exists as FY2023 (10-K) minus the 9-month YTD — the shape
    # real EDGAR data has, since there is no Q4 10-Q.
    revenue_units = [
        _unit("2023-07-01", "2023-09-30", 500_000_000, fp="Q3"),
        _unit("2023-01-01", "2023-09-30", 1_450_000_000, fp="Q3"),           # 9M YTD 2023
        _unit("2023-01-01", "2023-12-31", 1_950_000_000, form="10-K", fp="FY"),  # FY2023 → Q4 = 500M
        _unit("2024-01-01", "2024-03-31", 510_000_000, fp="Q1"),
        _unit("2024-04-01", "2024-06-30", 530_000_000, fp="Q2"),
        _unit("2024-07-01", "2024-09-30", 550_000_000, fp="Q3"),
    ]
    # Cash-flow items are YTD only: 6M and 9M. Q3 D&A = 9M − 6M = 30M.
    da_units = [
        _unit("2024-01-01", "2024-06-30", 50_000_000, fp="Q2"),
        _unit("2024-01-01", "2024-09-30", 80_000_000, fp="Q3"),
        # A stray Q1 3-month value must NOT be picked up for Q3.
        _unit("2024-01-01", "2024-03-31", 24_000_000, fp="Q1"),
    ]
    return {
        "facts": {
            "us-gaap": {
                "Revenues": {"units": {"USD": revenue_units}},
                "OperatingExpenses": {"units": {"USD": [
                    _unit("2024-07-01", "2024-09-30", 400_000_000),
                ]}},
                "OperatingIncomeLoss": {"units": {"USD": [
                    _unit("2024-07-01", "2024-09-30", 110_000_000),
                ]}},
                "DepreciationDepletionAndAmortization": {"units": {"USD": da_units}},
            }
        }
    }


def test_build_edgar_scenario_derives_q4_and_compares_same_quarter_last_year():
    scenario = build_edgar_scenario("ACME", "Acme Corp", _fake_edgar_facts(), fed_rate=5.0)

    assert scenario is not None
    assert scenario["company"] == "Acme Corp (NASDAQ/NYSE: ACME)"
    assert scenario["financials"]["revenue_q3_actual"] == 550_000_000
    # Prior year is Q3 2023, found 4 quarters back only because Q4 2023 was
    # derived from the 10-K: (550M − 500M) / 500M = 10%
    assert scenario["financials"]["revenue_q3_prior_year"] == 500_000_000
    assert scenario["financials"]["revenue_growth_yoy"] == 10.0
    assert [q["revenue"] for q in scenario["revenue_history"]] == [
        500_000_000, 500_000_000, 510_000_000, 530_000_000, 550_000_000,
    ]
    assert scenario["revenue_history"][1]["period"].startswith("Q4")
    assert scenario["period"] == "Q3 (quarter ended 2024-09-30)"
    assert scenario["macro_context"]["fed_funds_rate"] == 5.0


def test_build_edgar_scenario_lines_up_ytd_cash_flow_items_with_the_quarter():
    scenario = build_edgar_scenario("ACME", "Acme Corp", _fake_edgar_facts())
    # EBITDA = Q3 operating income 110M + Q3 D&A (80M − 50M = 30M), not the Q1 24M
    assert scenario["financials"]["ebitda"] == 140_000_000


def test_build_edgar_scenario_guidance_is_the_model_forecast():
    scenario = build_edgar_scenario("ACME", "Acme Corp", _fake_edgar_facts())
    fwd, fc = scenario["forward_guidance"], scenario["model_forecast"]
    # Q4 2023 500M × (550M / 500M) = 550M; 5 quarters → no backtest → ±3%
    assert fc["base"] == 550_000_000
    assert fwd["source"] == "model"
    assert (fwd["q4_revenue_low"], fwd["q4_revenue_high"]) == (533_500_000, 566_500_000)
    # OpEx held at Q3's 400/550 share of revenue
    assert fwd["q4_opex_projected"] == 400_000_000
    # no invented full-year target
    assert "fy2024_revenue_target" not in fwd


def test_quarterly_series_stops_at_a_gap():
    us_gaap = {"Revenues": {"units": {"USD": [
        _unit("2022-07-01", "2022-09-30", 1),          # isolated — gap before 2023
        _unit("2023-07-01", "2023-09-30", 2),
        _unit("2023-10-01", "2023-12-31", 3, form="10-K", fp="FY"),
    ]}}}
    assert [q["val"] for q in _quarterly_series(us_gaap, "Revenues")] == [2, 3]


def test_restated_values_override_originals():
    entries = _collect_entries({"Revenues": {"units": {"USD": [
        _unit("2024-07-01", "2024-09-30", 100, filed="2024-11-01"),
        _unit("2024-07-01", "2024-09-30", 95, filed="2025-11-01"),   # restated in next year's 10-Q
    ]}}}, "Revenues")
    assert _quarter_value(entries, "2024-09-30") == 95


def test_build_edgar_scenario_returns_none_without_revenue_data():
    facts = {"facts": {"us-gaap": {}}}
    assert build_edgar_scenario("ACME", "Acme Corp", facts) is None
