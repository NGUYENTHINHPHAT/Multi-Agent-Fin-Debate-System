"""Pure eval checks for debate output — no API calls, no I/O.

These are heuristics, not ground truth: groundedness in particular will have
false positives (an agent legitimately doing arithmetic on two real figures
produces a third number that won't appear verbatim in the scenario). Treat
flagged figures as "worth a human glance," not an automatic fail — that's why
run_evals.py doesn't hard-fail the run on groundedness alone, only on format
compliance.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ── CFO output format compliance ─────────────────────────────────────────────
# Matched against markdown heading lines, case-insensitively. The guidance
# heading carries the period ("## GUIDANCE RECOMMENDATION — Q2 (next quarter)",
# or "## Q4 GUIDANCE RECOMMENDATION" in older runs), so match the name only.
REQUIRED_CFO_SECTIONS = [
    "EXECUTIVE SUMMARY",
    "GUIDANCE RECOMMENDATION",
    "TOP 3 RISKS TO GUIDANCE",
    "BOARD RECOMMENDATION",
    "DISSENTING VIEW",
]
VALID_GUIDANCE_CALLS = ("MAINTAIN", "RAISE", "LOWER")


@dataclass
class FormatCheckResult:
    ok: bool
    missing_sections: list[str] = field(default_factory=list)
    has_guidance_call: bool = False

    @property
    def summary(self) -> str:
        if self.ok:
            return "PASS"
        problems = []
        if self.missing_sections:
            problems.append(f"missing sections: {self.missing_sections}")
        if not self.has_guidance_call:
            problems.append(f"no {VALID_GUIDANCE_CALLS} call found in BOARD RECOMMENDATION")
        return "FAIL — " + "; ".join(problems)


def check_cfo_format(cfo_output: str) -> FormatCheckResult:
    """Checks the CFO's output against the exact structure mandated by CFO_SYSTEM
    in agents.py. This is a hard, deterministic check — the system prompt gives
    the model an explicit template, so drift here means the model isn't
    following instructions (or the template needs updating)."""
    headings = [line.upper() for line in cfo_output.splitlines() if line.lstrip().startswith("##")]
    missing = [s for s in REQUIRED_CFO_SECTIONS if not any(s in h for h in headings)]
    has_call = any(call in cfo_output.upper() for call in VALID_GUIDANCE_CALLS)
    return FormatCheckResult(ok=not missing and has_call, missing_sections=missing, has_guidance_call=has_call)


# ── Groundedness ──────────────────────────────────────────────────────────────
_DOLLAR_FIGURE_RE = re.compile(
    r"\$\s?([\d,]+(?:\.\d+)?)\s?(million|billion|M|B|K)?\b", re.IGNORECASE
)
_SUFFIX_MULTIPLIER = {"k": 1_000, "m": 1_000_000, "million": 1_000_000, "b": 1_000_000_000, "billion": 1_000_000_000}


def extract_dollar_figures(text: str) -> list[float]:
    """Pulls every $-prefixed number out of free text and normalizes it to raw
    dollars (so "$521M" and "$521,000,000" both become 521000000.0)."""
    figures = []
    for number_str, suffix in _DOLLAR_FIGURE_RE.findall(text):
        try:
            value = float(number_str.replace(",", ""))
        except ValueError:
            continue
        multiplier = _SUFFIX_MULTIPLIER.get(suffix.lower(), 1)
        figures.append(value * multiplier)
    return figures


def _known_numeric_values(scenario: dict) -> list[float]:
    values = []
    for section in ("financials", "forward_guidance", "macro_context"):
        for v in scenario.get(section, {}).values():
            if isinstance(v, (int, float)):
                values.append(float(v))
    # risks/opportunities are narrative strings that often carry their own real
    # figures, e.g. "3 enterprise deals ($47M TCV) slipped to Q4" — those are
    # legitimate scenario facts too, just not in the numeric dicts above.
    for section in ("risks", "opportunities"):
        for item in scenario.get(section, []):
            if isinstance(item, str):
                values.extend(extract_dollar_figures(item))
    # The deterministic model forecast (base/range, EBITDA scenarios,
    # sensitivity grid) is source data the agents are told to cite.
    values.extend(_forecast_dollar_values(scenario))
    return values


def _forecast_dollar_values(scenario: dict) -> list[float]:
    from forecast import get_model_forecast, grounding_values
    return grounding_values(get_model_forecast(scenario))


# Percentages, day-counts, and ratios (gross_margin, churn_rate, fed_funds_rate,
# ...) live in the same scenario dicts as real dollar figures but aren't
# dollar-scale — every scenario's actual $ values run in the hundreds of
# millions. Gating the two derivations below on this floor keeps them from
# "explaining away" a small invented dollar figure via a coincidental match
# against a percentage field.
_DOLLAR_SCALE_FLOOR = 1_000_000


def _implied_million_billion_values(known: list[float]) -> list[float]:
    """Finance prose routinely states a headline figure once with its
    magnitude suffix ("$530M") and refers back to it bare a sentence or two
    later ("...down from 530..."). extract_dollar_figures has no way to know
    that second mention meant millions, so it comes back as a literal $530 —
    six orders of magnitude off from the real, already-grounded number.
    Treating "known dollar value with the M/B implied" as grounded too
    catches that class without loosening the check for anything else."""
    implied = []
    for k in known:
        if abs(k) >= _DOLLAR_SCALE_FLOOR:
            implied.append(k / 1_000_000)
        if abs(k) >= 1_000_000_000:
            implied.append(k / 1_000_000_000)
    return implied


def _structured_dollar_values(scenario: dict) -> list[float]:
    """financials + forward_guidance only, at dollar scale — the coherent,
    same-entity figures a model would actually combine arithmetically (this
    quarter's revenue minus opex, this year's revenue vs last year's, ...).
    Deliberately excludes macro_context and risks/opportunities narrative
    figures: those are one-off, unrelated numbers (e.g. REIT1's "$840M debt
    maturing" risk note), and pairing them with unrelated financials produces
    numeric coincidences with no real meaning — e.g. $840M + $156M FFO lands
    within 3% of a genuinely invented $999M, which would hide it instead of
    catching a legitimate derivation."""
    values = [
        float(v)
        for section in ("financials", "forward_guidance")
        for v in scenario.get(section, {}).values()
        if isinstance(v, (int, float)) and abs(v) >= _DOLLAR_SCALE_FLOOR
    ]
    # Model base/low/high are same-entity figures too (e.g. "guidance midpoint
    # is $0.6M below the model base"). The sensitivity grid is left out: 25
    # cells would make pairwise sums match almost anything.
    from forecast import get_model_forecast
    fc = get_model_forecast(scenario) or {}
    values += [float(fc[k]) for k in ("base", "low", "high") if fc.get(k)]
    return values


def _pairwise_derived_values(dollar_scale: list[float]) -> list[float]:
    """An agent legitimately doing arithmetic on two real dollar figures (e.g.
    revenue minus opex, or this year's revenue minus last year's) produces a
    third real number that won't appear verbatim anywhere in the scenario
    data. Accepting sums/differences of dollar-scale pairs as grounded too
    catches that case without accepting arbitrary invented numbers."""
    derived = []
    for i, a in enumerate(dollar_scale):
        for b in dollar_scale[i + 1:]:
            derived.append(a + b)
            derived.append(abs(a - b))
    return derived


def find_ungrounded_figures(text: str, scenario: dict, tolerance: float = 0.03) -> list[float]:
    """Returns $ figures mentioned in `text` that don't approximately match any
    numeric value in the scenario — directly, with an implied million/billion
    suffix (a bare repeat mention of an already-cited figure), or as the
    sum/difference of two known dollar-scale values (legitimate arithmetic).
    A non-empty result is a hint the model may be inventing numbers, not proof."""
    known = _known_numeric_values(scenario)
    acceptable = (
        known
        + _implied_million_billion_values(known)
        + _pairwise_derived_values(_structured_dollar_values(scenario))
    )
    ungrounded = []
    for figure in extract_dollar_figures(text):
        if not any(abs(figure - k) / max(abs(k), 1.0) < tolerance for k in acceptable):
            ungrounded.append(figure)
    return ungrounded


# ── Escalation calibration ────────────────────────────────────────────────────
def stress_scenario(scenario: dict) -> dict:
    """Returns a deep-enough copy of `scenario` mutated to look clearly worse —
    opex inflated, guidance range compressed, and a severe new risk appended —
    so we can check whether the Risk Officer's ESCALATE decision actually
    responds to input severity rather than defaulting to one answer."""
    import copy
    stressed = copy.deepcopy(scenario)
    fwd = stressed["forward_guidance"]
    for key in ("q4_opex_projected",):
        if key in fwd:
            fwd[key] = int(fwd[key] * 1.35)
    for key in ("q4_revenue_low", "q4_revenue_high"):
        if key in fwd:
            fwd[key] = int(fwd[key] * 0.85)
    stressed["risks"] = list(stressed.get("risks", [])) + [
        "URGENT: Largest customer (14% of revenue) issued formal churn notice this week",
    ]
    fin = stressed.get("financials", {})
    if "operating_expenses" in fin:
        fin["operating_expenses"] = int(fin["operating_expenses"] * 1.2)
    return stressed
