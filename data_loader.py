"""
Data Loader — Real financial data from SEC EDGAR + pre-built scenarios
SEC EDGAR API: https://data.sec.gov/api/xbrl/companyfacts/{CIK}.json
No API key needed — free public data.
"""

import asyncio
import json
import os
from datetime import datetime
from typing import Optional
import httpx

from forecast import build_model_forecast

# ── FRED (Federal Reserve Economic Data) ─────────────────────────────────────
FRED_API_KEY = os.environ.get("FRED_API_KEY", "")
FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"
FRED_FALLBACK_RATE = 4.33  # used when no API key or fetch fails


async def fetch_fed_funds_rate() -> float:
    """Fetch the latest effective federal funds rate from FRED.

    Requires FRED_API_KEY env var (free at fred.stlouisfed.org/docs/api/api_key.html).
    Returns the hardcoded fallback if key is missing or request fails.
    """
    if not FRED_API_KEY:
        return FRED_FALLBACK_RATE
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(FRED_BASE, params={
                "series_id":  "FEDFUNDS",
                "api_key":    FRED_API_KEY,
                "sort_order": "desc",
                "limit":      1,
                "file_type":  "json",
            })
            if resp.status_code == 200:
                observations = resp.json().get("observations", [])
                if observations:
                    return float(observations[0]["value"])
    except Exception:
        pass
    return FRED_FALLBACK_RATE


# ── Real SEC EDGAR Fetcher ────────────────────────────────────────────────────
EDGAR_BASE = "https://data.sec.gov/api/xbrl/companyfacts"
EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
EDGAR_HEADERS = {"User-Agent": "finance-agent-demo cherry.07.skr@gmail.com"}

TICKER_TO_CIK = {
    # Real companies (CIK numbers from SEC EDGAR)
    "CRM":  "0001108524",  # Salesforce
    "ADBE": "0000796343",  # Adobe
    "NOW":  "0001373715",  # ServiceNow
    "WDAY": "0001327811",  # Workday
    "SNOW": "0001640147",  # Snowflake
}


async def lookup_cik_by_ticker(ticker: str) -> Optional[tuple]:
    """Return (cik_padded, company_name) for any US public ticker via EDGAR."""
    #Central Index Key
    ticker = ticker.upper()
    if ticker in TICKER_TO_CIK:
        return TICKER_TO_CIK[ticker], ticker

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(EDGAR_TICKERS_URL, headers=EDGAR_HEADERS)
            if resp.status_code == 200:
                for entry in resp.json().values():
                    if entry.get("ticker", "").upper() == ticker:
                        cik = str(entry["cik_str"]).zfill(10)
                        return cik, entry.get("title", ticker)
    except Exception:
        pass
    return None


async def fetch_edgar_facts(cik: str) -> Optional[dict]:
    """Fetch company facts from SEC EDGAR (real public data, no auth needed)."""
    url = f"{EDGAR_BASE}/CIK{cik}.json"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers=EDGAR_HEADERS)
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        pass
    return None


# ── Quarter extraction ────────────────────────────────────────────────────────
# XBRL company facts mix three shapes of duration data:
#   - 3-month values (most income-statement items in a 10-Q)
#   - year-to-date values (cash-flow items: 6- and 9-month in 10-Qs)
#   - annual values (10-K) — there is no Q4 10-Q, so Q4 only exists as
#     annual minus the 9-month year-to-date figure.
# _quarter_value() handles all three, so every quarter (Q4 included) and every
# line item (D&A, operating cash flow, capex) lines up on the same period.
_QUARTER_DAYS = (60, 105)
_ONE_QUARTER_APART = (75, 105)
_CONTIGUOUS_QUARTERS = (80, 100)


def _days(start: str, end: str) -> int:
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).days


def _collect_entries(us_gaap: dict, *field_names: str) -> list:
    """All 10-Q/10-K duration entries across `field_names`, one per
    (start, end) — the most recently filed wins, so restatements override.

    Merging across field names handles companies that switched GAAP concepts
    (e.g. Revenues → RevenueFromContractWithCustomer... after ASC 606)."""
    by_period = {}
    for name in field_names:
        for u in us_gaap.get(name, {}).get("units", {}).get("USD", []):
            form = u.get("form", "")
            start, end = u.get("start"), u.get("end")
            if not (form.startswith("10-Q") or form.startswith("10-K")) or not start or not end:
                continue
            try:
                _days(start, end)
            except ValueError:
                continue
            key = (start, end)
            if key not in by_period or u.get("filed", "") > by_period[key].get("filed", ""):
                by_period[key] = u
    return list(by_period.values())


def _quarter_value(entries: list, end: str) -> Optional[float]:
    """The 3-month value for the quarter ending `end`: reported directly, or
    derived as year-to-date minus the previous year-to-date (Q2 = 6M − Q1,
    Q3 = 9M − 6M, Q4 = annual − 9M)."""
    ending = [u for u in entries if u["end"] == end]
    for u in ending:
        if _QUARTER_DAYS[0] <= _days(u["start"], end) <= _QUARTER_DAYS[1]:
            return u["val"]
    for ytd in ending:
        if _days(ytd["start"], end) <= _QUARTER_DAYS[1]:
            continue
        for prev in entries:
            if (prev["start"] == ytd["start"]
                    and _ONE_QUARTER_APART[0] <= _days(prev["end"], end) <= _ONE_QUARTER_APART[1]):
                return ytd["val"] - prev["val"]
    return None


def _fiscal_period(entries: list, end: str) -> str:
    """Fiscal quarter label for the quarter ending `end`. 10-Q entries carry
    it in `fp`; a quarter that only appears in a 10-K is Q4."""
    ending = [u for u in entries if u["end"] == end]
    for u in ending:
        if u.get("form", "").startswith("10-Q") and str(u.get("fp", "")).startswith("Q"):
            return u["fp"]
    return "Q4" if any(u.get("form", "").startswith("10-K") for u in ending) else "Q?"


def _quarterly_series(us_gaap: dict, *field_names: str) -> list:
    """Most recent unbroken run of quarterly values, oldest → newest, as
    [{"end", "val", "fp"}]. A gap (a quarter that can't be reconstructed)
    ends the run, so "4 quarters back" always means the same quarter last year."""
    entries = _collect_entries(us_gaap, *field_names)
    series = []
    for end in sorted({u["end"] for u in entries}):
        val = _quarter_value(entries, end)
        if val is not None:
            series.append({"end": end, "val": val, "fp": _fiscal_period(entries, end)})
    if not series:
        return []
    run = [series[-1]]
    for q in reversed(series[:-1]):
        if _CONTIGUOUS_QUARTERS[0] <= _days(q["end"], run[0]["end"]) <= _CONTIGUOUS_QUARTERS[1]:
            run.insert(0, q)
        else:
            break
    return run


REVENUE_FIELDS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
)
HISTORY_QUARTERS = 12   # quarters of history kept on the scenario


def build_edgar_scenario(ticker: str, company_name: str, facts: dict, fed_rate: float = FRED_FALLBACK_RATE) -> Optional[dict]:
    """Build an agent-compatible scenario dict from raw EDGAR company facts."""
    us_gaap = facts.get("facts", {}).get("us-gaap", {})

    revenue_series = _quarterly_series(us_gaap, *REVENUE_FIELDS)
    if not revenue_series:
        return None

    latest = revenue_series[-1]
    end_date = latest["end"]
    rev_current = latest["val"]
    rev_prior = revenue_series[-5]["val"] if len(revenue_series) >= 5 else 0
    rev_growth = round((rev_current - rev_prior) / rev_prior * 100, 2) if rev_prior else 0.0

    def at_latest(*fields):
        return _quarter_value(_collect_entries(us_gaap, *fields), end_date)

    gross_profit = at_latest("GrossProfit")
    gross_margin = round(gross_profit / rev_current * 100, 1) if gross_profit is not None and rev_current else None

    operating_income = at_latest("OperatingIncomeLoss")
    opex = at_latest("OperatingExpenses")
    if opex is None and gross_profit is not None and operating_income is not None:
        opex = gross_profit - operating_income   # OpEx = gross profit − operating income

    da = at_latest("DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
                   "DepreciationAmortizationAndAccretionNet")
    ebitda, ebitda_margin = None, None
    if operating_income is not None:
        ebitda = operating_income + (da or 0)
        ebitda_margin = round(ebitda / rev_current * 100, 1) if rev_current else None

    op_cash = at_latest("NetCashProvidedByUsedInOperatingActivities")
    capex = at_latest("PaymentsToAcquirePropertyPlantAndEquipment")
    fcf = op_cash - capex if op_cash is not None and capex is not None else None

    fp = latest["fp"]
    _next = {"Q1": "Q2", "Q2": "Q3", "Q3": "Q4", "Q4": "Q1"}
    period = f"{fp} (quarter ended {end_date})"
    next_period = f"{_next.get(fp, 'Next Q')} (next quarter)"

    history = [
        {"period": f"{q['fp']} · {q['end']}", "end": q["end"], "revenue": q["val"]}
        for q in revenue_series[-HISTORY_QUARTERS:]
    ]

    scenario = {
        "company": f"{company_name} (NASDAQ/NYSE: {ticker.upper()})",
        "period": period,
        "next_period": next_period,
        "context": f"Live SEC EDGAR data — most recent quarter ended {end_date}",
        "data_source": f"SEC EDGAR XBRL (10-Q/10-K, quarter ended {end_date})",
        "financials": {
            "revenue_q3_actual": rev_current,
            "revenue_q3_prior_year": rev_prior,
            "revenue_growth_yoy": rev_growth,
            "gross_margin": gross_margin or 0,
            "operating_expenses": opex or 0,
            "ebitda": ebitda or 0,
            "ebitda_margin": ebitda_margin or 0,
            "free_cash_flow": fcf or 0,
            "net_revenue_retention": None,
            "customer_churn_rate": None,
        },
        "revenue_history": history,
        "macro_context": {
            "fed_funds_rate": fed_rate,
            "data_note": "SEC filings carry no management guidance; the guidance range is the model forecast",
        },
        "risks": [
            "Guidance range is a model forecast — check the latest earnings call for management's official outlook",
            "Macro headwinds: elevated interest rates and uncertain consumer demand",
            "Competitive pricing pressure across the sector",
        ],
        "opportunities": [
            "AI integration opportunities across product lines",
            "International expansion potential in underpenetrated markets",
            "Operating leverage as revenue scales",
        ],
    }

    fc = build_model_forecast(scenario)
    opex_ratio = (opex / rev_current) if opex and rev_current else 0
    scenario["forward_guidance"] = {
        "source": "model",
        "q4_revenue_low": fc["low"],
        "q4_revenue_high": fc["high"],
        # Holds OpEx as a constant share of revenue at the model's base case.
        "q4_opex_projected": round(fc["base"] * opex_ratio),
    }
    scenario["model_forecast"] = fc
    return scenario


def extract_revenue_data(facts: dict) -> Optional[dict]:
    """Extract recent revenue figures from EDGAR facts (legacy helper)."""
    try:
        us_gaap = facts.get("facts", {}).get("us-gaap", {})
        revenues = us_gaap.get("Revenues", us_gaap.get("RevenueFromContractWithCustomerExcludingAssessedTax", {}))
        units = revenues.get("units", {}).get("USD", [])
        quarterly = [u for u in units if u.get("form") == "10-Q" and u.get("fp") in ["Q1","Q2","Q3","Q4"]]
        quarterly.sort(key=lambda x: x.get("end", ""), reverse=True)
        return quarterly[:4] if quarterly else None
    except Exception:
        return None


# ── Pre-Built Realistic Scenarios ──────────────────────────────────────────────
# These are modeled after real company dynamics but are fictional composites.
# Interviewers see real-looking financial data without IP concerns.

SCENARIOS = {
    "TCORP": {
        "company": "TechCorp Inc. (NASDAQ: TCORP)",
        "period": "Q3 2024",
        "next_period": "Q4 2024",
        "context": "Mid-cap SaaS company, $2.1B ARR, facing macro headwinds and competitive pricing pressure",
        "data_source": "Synthetic — modeled after SaaS industry benchmarks (OpenView, Bessemer)",
        "financials": {
            "revenue_q3_actual": 521_000_000,
            "revenue_q3_prior_year": 487_000_000,
            "revenue_growth_yoy": 6.98,
            "gross_margin": 71.2,
            "operating_expenses": 398_000_000,
            "ebitda": 89_000_000,
            "ebitda_margin": 17.1,
            "free_cash_flow": 62_000_000,
            "net_revenue_retention": 108,
            "customer_churn_rate": 4.2,
            "sales_cycle_days": 94,
            "cac_payback_months": 28,
        },
        "revenue_history": [  # quarterly, oldest → newest; ends at the current quarter
            {"period": "Q4 2022", "revenue": 448_000_000},
            {"period": "Q1 2023", "revenue": 462_000_000},
            {"period": "Q2 2023", "revenue": 474_000_000},
            {"period": "Q3 2023", "revenue": 487_000_000},
            {"period": "Q4 2023", "revenue": 503_000_000},
            {"period": "Q1 2024", "revenue": 506_000_000},
            {"period": "Q2 2024", "revenue": 514_000_000},
            {"period": "Q3 2024", "revenue": 521_000_000},
        ],
        "forward_guidance": {
            "q4_revenue_low": 530_000_000,
            "q4_revenue_high": 545_000_000,
            "q4_opex_projected": 410_000_000,
            "fy2024_revenue_target": 2_080_000_000,
        },
        "macro_context": {
            "fed_funds_rate": 5.25,
            "enterprise_software_growth_sector": 8.3,
            "customer_segment_IT_budget_freeze_pct": 34,
            "competitor_pricing_cuts_pct": 12,
        },
        "risks": [
            "3 enterprise deals ($47M TCV) slipped to Q4 from Q3",
            "Key sales VP departed; replacement hired but ramping",
            "New EU data residency requirements affecting EMEA expansion",
            "AWS partnership renegotiation pending — potential 2pp margin impact",
        ],
        "opportunities": [
            "AI add-on module launched — $8M ARR in first 60 days",
            "Federal vertical pipeline up 41% YoY",
            "India R&D center reduces engineering cost by ~$15M annualized",
        ],
    },

    "MFGCO": {
        "company": "ManufactureCo Holdings (NYSE: MFGCO)",
        "period": "Q3 2024",
        "next_period": "Q4 2024",
        "context": "Industrial manufacturer, $4.8B revenue, navigating supply chain normalization and energy cost headwinds",
        "data_source": "Synthetic — modeled after S&P 500 industrial sector averages",
        "financials": {
            "revenue_q3_actual": 1_210_000_000,
            "revenue_q3_prior_year": 1_180_000_000,
            "revenue_growth_yoy": 2.54,
            "gross_margin": 34.8,
            "operating_expenses": 398_000_000,
            "ebitda": 218_000_000,
            "ebitda_margin": 18.0,
            "free_cash_flow": 142_000_000,
            "net_revenue_retention": None,  # N/A for manufacturing
            "customer_churn_rate": None,
            "inventory_days": 68,
            "backlog_value": 2_340_000_000,
        },
        "revenue_history": [  # quarterly, oldest → newest; ends at the current quarter
            {"period": "Q4 2022", "revenue": 1_150_000_000},
            {"period": "Q1 2023", "revenue": 1_120_000_000},
            {"period": "Q2 2023", "revenue": 1_165_000_000},
            {"period": "Q3 2023", "revenue": 1_180_000_000},
            {"period": "Q4 2023", "revenue": 1_175_000_000},
            {"period": "Q1 2024", "revenue": 1_140_000_000},
            {"period": "Q2 2024", "revenue": 1_190_000_000},
            {"period": "Q3 2024", "revenue": 1_210_000_000},
        ],
        "forward_guidance": {
            "q4_revenue_low": 1_180_000_000,
            "q4_revenue_high": 1_220_000_000,
            "q4_opex_projected": 395_000_000,
            "fy2024_revenue_target": 4_810_000_000,
        },
        "macro_context": {
            "fed_funds_rate": 5.25,
            "industrial_pmi": 47.2,  # Contraction territory
            "energy_cost_yoy_increase_pct": 18.4,
            "steel_price_qoq_change_pct": -3.2,
        },
        "risks": [
            "PMI at 47.2 signals potential demand softening in H1 2025",
            "Energy costs up 18% YoY — squeezing gross margins",
            "Two Tier-1 auto customers deferring 2025 orders",
            "Port congestion impacting just-in-time inventory targets",
        ],
        "opportunities": [
            "Defense backlog of $890M — multi-year visibility",
            "Reshoring tailwinds driving domestic capacity inquiries +28%",
            "Automation capex reducing labor cost by est. $22M/year by 2026",
        ],
    },

    "REIT1": {
        "company": "PropTrust Commercial REIT (NYSE: REIT1)",
        "period": "Q3 2024",
        "next_period": "Q4 2024",
        "context": "Diversified commercial REIT, $12B assets, navigating office vacancy and rate environment",
        "data_source": "Synthetic — modeled after NAREIT commercial REIT benchmarks",
        "financials": {
            "revenue_q3_actual": 318_000_000,
            "revenue_q3_prior_year": 309_000_000,
            "revenue_growth_yoy": 2.91,
            "gross_margin": 62.1,
            "operating_expenses": 198_000_000,
            "ebitda": 182_000_000,
            "ebitda_margin": 57.2,
            "funds_from_operations": 156_000_000,  # FFO — key REIT metric
            "occupancy_rate": 87.4,
            "weighted_avg_lease_term_years": 6.2,
            "debt_to_ebitda": 7.8,
        },
        "revenue_history": [  # quarterly, oldest → newest; ends at the current quarter
            {"period": "Q4 2022", "revenue": 300_000_000},
            {"period": "Q1 2023", "revenue": 303_000_000},
            {"period": "Q2 2023", "revenue": 306_000_000},
            {"period": "Q3 2023", "revenue": 309_000_000},
            {"period": "Q4 2023", "revenue": 311_000_000},
            {"period": "Q1 2024", "revenue": 313_000_000},
            {"period": "Q2 2024", "revenue": 316_000_000},
            {"period": "Q3 2024", "revenue": 318_000_000},
        ],
        "forward_guidance": {
            "q4_revenue_low": 312_000_000,
            "q4_revenue_high": 325_000_000,
            "q4_opex_projected": 201_000_000,
            "fy2024_ffo_per_share_target": 4.82,
        },
        "macro_context": {
            "fed_funds_rate": 5.25,
            "10yr_treasury_yield": 4.68,
            "office_vacancy_national_pct": 19.6,
            "cap_rate_spread_vs_treasuries_bps": 142,
        },
        "risks": [
            "Office segment vacancy at 23% — well above pre-COVID levels",
            "Debt refinancing: $840M maturing in 2025 at current rate environment",
            "Two anchor tenants (15% of office revenue) not renewing",
            "Rising insurance costs in coastal markets (+31% YoY)",
        ],
        "opportunities": [
            "Industrial/logistics assets now 38% of portfolio — 96.4% occupied",
            "Data center conversion of 2 office buildings — $180M capex, 7.1% yield",
            "Life sciences demand absorbing 400K sqft in Boston/San Diego",
        ],
    },
}


# Model forecasts are pure functions of revenue history, so compute them once.
for _scenario in SCENARIOS.values():
    _scenario["model_forecast"] = build_model_forecast(_scenario)


def get_scenario_by_ticker(ticker: str) -> Optional[dict]:
    """Return pre-built scenario or None if ticker not found."""
    return SCENARIOS.get(ticker.upper())


def get_all_scenarios() -> dict:
    return SCENARIOS


async def fetch_real_scenario(ticker: str) -> Optional[dict]:
    """Fetch a live scenario for any US public ticker from SEC EDGAR.

    Falls back to pre-built scenarios first; fetches from EDGAR for all others.
    Fetches EDGAR facts and FRED fed funds rate in parallel.
    """
    ticker = ticker.upper().strip()
    if ticker in SCENARIOS:
        return SCENARIOS[ticker]

    result = await lookup_cik_by_ticker(ticker)
    if not result:
        return None
    cik, company_name = result

    facts, fed_rate = await asyncio.gather(
        fetch_edgar_facts(cik),
        fetch_fed_funds_rate(),
    )
    if not facts:
        return None

    return build_edgar_scenario(ticker, company_name, facts, fed_rate)


# ── Data Source Guide for Interviewers ─────────────────────────────────────────
DATA_SOURCES_GUIDE = """
REAL DATA SOURCES FOR PRODUCTION VERSION
=========================================

1. SEC EDGAR (FREE, no API key)
   - URL: https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json
   - Contains: All GAAP financials from 10-Q/10-K filings
   - Coverage: All US public companies
   - Code: See fetch_edgar_facts() in this file

2. Financial Modeling Prep (FMP)
   - URL: https://financialmodelingprep.com/developer/docs/
   - Free tier: 250 calls/day
   - Contains: Income statement, balance sheet, cash flow, segments
   - Best for: Structured quarterly data, ready to consume

3. Alpha Vantage (FREE tier)
   - URL: https://www.alphavantage.co/
   - Free tier: 25 calls/day
   - Contains: Earnings, revenue estimates, analyst consensus

4. EDGAR Full-Text Search
   - URL: https://efts.sec.gov/LATEST/search-index?q="Q3+2024"&dateRange=custom&startdt=2024-10-01&enddt=2024-11-30&forms=10-Q
   - Use to find actual 10-Q text with MD&A sections

5. OpenBB (Open Source Bloomberg Terminal)
   - GitHub: openbb-finance/OpenBBTerminal
   - Python SDK for standardized financial data from 20+ providers

6. Macro Data (FREE)
   - Fed FRED API: https://fred.stlouisfed.org/docs/api/fred/
   - BLS API: https://www.bls.gov/developers/
   - Contains: Interest rates, CPI, PPI, employment
"""

if __name__ == "__main__":
    print(DATA_SOURCES_GUIDE)
    print("\nAvailable scenarios:", list(SCENARIOS.keys()))
