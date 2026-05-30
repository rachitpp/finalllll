"""
Deterministic entitlement calculator.

Industry pattern: keep the LLM on what it is good at (reading a messy rate
table out of retrieved context) and move the part it is unreliable at
(multi-step arithmetic across many bands, cities and scenarios) into plain
Python. This removes the two prompt-only failure modes we observed:
  * wrong/fabricated arithmetic, and
  * answers truncated mid-calculation when hidden thinking + a long multi-band
    breakdown overran the token budget.

Pipeline:
    looks_like_entitlement_calc(query)          cheap regex gate
    extract_entitlement_inputs(query, context)  LLM  -> validated structs
    compute_entitlement(legs, rates)            pure arithmetic
    render_entitlement(result, citation)        deterministic markdown

compute_* and render_* take no LLM and no network, so they are unit-tested
directly (see eval/test_entitlement.py). Extraction is isolated and FAILS
CLOSED: on any doubt it returns None and the caller falls back to the normal
LLM answer path, so this can never make a calc query worse than today.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from llm.models import get_cached_llm
from llm.prompts import ENTITLEMENT_EXTRACT_PROMPT
from utils.logger import get_logger

logger = get_logger(__name__)

_VALID_CATEGORIES = {"A", "B", "C"}


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Leg:
    """One city stop in the trip."""
    city: str
    category: str  # "A" | "B" | "C"
    days: int


@dataclass(frozen=True)
class Rate:
    """Per-day rates for one (band, city-category) cell of the policy table."""
    band: str
    category: str
    la: int  # Lodging Allowance (with bills)
    ba: int  # Boarding Allowance
    da: int  # Daily Allowance (own arrangement)


@dataclass
class LegLine:
    """A single rendered arithmetic line: city, per-day rate, days, subtotal."""
    city: str
    per_day: int
    days: int
    subtotal: int


@dataclass
class BandTotal:
    band: str
    with_bills_total: int
    own_arrangement_total: int
    with_bills_legs: List[LegLine] = field(default_factory=list)
    own_legs: List[LegLine] = field(default_factory=list)


@dataclass
class EntitlementResult:
    legs: List[Leg]
    band_totals: List[BandTotal]
    missing_bands: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# 1. Intent gate (cheap, deterministic — avoids an extraction call per query)
# --------------------------------------------------------------------------
_DURATION_RE = re.compile(r"\b\d+\s*(?:day|days|night|nights)\b|\bweek\b", re.I)
_MONEY_TERMS = (
    "entitlement", "claim", "allowance", "how much",
    "total", "reimburs", "per day", "daily allowance",
)


def looks_like_entitlement_calc(query: str) -> bool:
    """True when the query asks for a multi-day money total.

    Requires BOTH a duration (a day/night count or "week") and an
    entitlement/claim/allowance term, so eligibility questions ("can I take a
    cab?") and band-mode questions ("can I fly?") do not trigger the
    calculator. Conservative on purpose: a false negative just falls through
    to the normal LLM path.
    """
    q = query.lower()
    return bool(_DURATION_RE.search(q)) and any(t in q for t in _MONEY_TERMS)


# --------------------------------------------------------------------------
# 2. Extraction (LLM, fails closed)
# --------------------------------------------------------------------------
def _strip_json_fence(text: str) -> str:
    """Remove ```json ... ``` fences the model sometimes adds around JSON."""
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def _coerce_int(value) -> Optional[int]:
    """Accept 4000, "4000", "4,000"; reject null / non-numeric -> None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        digits = value.replace(",", "").strip()
        if re.fullmatch(r"-?\d+", digits):
            return int(digits)
    return None


def _parse_payload(raw: str) -> Optional[Tuple[List[Leg], List[Rate]]]:
    """Validate the extraction JSON into Leg/Rate lists, or None on any defect.

    A Rate row is dropped unless LA, BA and DA are ALL present integers — this
    naturally excludes foreign-travel tables (single $ DA, no LA/BA split) so
    the calculator only ever fires on the domestic LA/BA/DA shape.
    """
    try:
        data = json.loads(_strip_json_fence(raw))
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None

    legs: List[Leg] = []
    for item in data.get("legs", []) or []:
        if not isinstance(item, dict):
            continue
        category = str(item.get("category", "")).strip().upper()
        days = _coerce_int(item.get("days"))
        city = str(item.get("city", "")).strip()
        if category in _VALID_CATEGORIES and days and days > 0 and city:
            legs.append(Leg(city=city, category=category, days=days))

    rates: List[Rate] = []
    for item in data.get("rates", []) or []:
        if not isinstance(item, dict):
            continue
        category = str(item.get("category", "")).strip().upper()
        band = str(item.get("band", "")).strip()
        la, ba, da = (_coerce_int(item.get(k)) for k in ("la", "ba", "da"))
        if (
            category in _VALID_CATEGORIES and band
            and la is not None and ba is not None and da is not None
            and la >= 0 and ba >= 0 and da >= 0
        ):
            rates.append(Rate(band=band, category=category, la=la, ba=ba, da=da))

    if not legs or not rates:
        return None
    return legs, rates


def extract_entitlement_inputs(
    query: str, context: str
) -> Optional[Tuple[List[Leg], List[Rate]]]:
    """Ask the LLM to copy the legs + rate cells out of context as JSON.

    Thinking is disabled (extraction is mechanical) and the prompt forbids
    inventing numbers (null when absent). Returns None on any LLM/parse/
    validation failure so the caller can fall back.
    """
    try:
        messages = ENTITLEMENT_EXTRACT_PROMPT.format_messages(
            context=context, question=query
        )
        raw = get_cached_llm(max_tokens=1024, thinking_budget=0).invoke(messages).content
        if isinstance(raw, list):  # Gemini may return content parts
            raw = "".join(
                p.get("text", "") for p in raw
                if isinstance(p, dict) and p.get("type") == "text"
            )
        return _parse_payload(raw or "")
    except Exception as e:  # noqa: BLE001 — extraction must never crash the answer
        logger.warning("Entitlement extraction failed (%r); falling back to LLM", e)
        return None


# --------------------------------------------------------------------------
# 3. Arithmetic (pure)
# --------------------------------------------------------------------------
def compute_entitlement(
    legs: List[Leg], rates: List[Rate]
) -> EntitlementResult:
    """Compute with-bills (LA+BA) and own-arrangement (DA) totals per band.

    A band is included only when the context supplied a rate for EVERY leg's
    city category; bands missing any needed cell are reported in
    ``missing_bands`` instead of being guessed. Band order follows first
    appearance in ``rates`` (the table's own top-down order).
    """
    by_bc = {(r.band, r.category): r for r in rates}

    bands: List[str] = []
    for r in rates:
        if r.band not in bands:
            bands.append(r.band)

    band_totals: List[BandTotal] = []
    missing: List[str] = []
    for band in bands:
        if any((band, leg.category) not in by_bc for leg in legs):
            missing.append(band)
            continue

        wb_legs, own_legs = [], []
        wb_total = own_total = 0
        for leg in legs:
            r = by_bc[(band, leg.category)]
            per_day_wb = r.la + r.ba
            sub_wb = per_day_wb * leg.days
            wb_legs.append(LegLine(leg.city, per_day_wb, leg.days, sub_wb))
            wb_total += sub_wb

            sub_own = r.da * leg.days
            own_legs.append(LegLine(leg.city, r.da, leg.days, sub_own))
            own_total += sub_own

        band_totals.append(BandTotal(
            band=band,
            with_bills_total=wb_total,
            own_arrangement_total=own_total,
            with_bills_legs=wb_legs,
            own_legs=own_legs,
        ))

    return EntitlementResult(legs=legs, band_totals=band_totals, missing_bands=missing)


# --------------------------------------------------------------------------
# 4. Rendering (pure)
# --------------------------------------------------------------------------
def _money(n: int) -> str:
    return f"Rs.{n:,}"


def _leg_clause(lines: List[LegLine]) -> str:
    parts = [
        f"{ln.city} {_money(ln.per_day)} × {ln.days} = {_money(ln.subtotal)}"
        for ln in lines
    ]
    return "; ".join(parts)


def render_entitlement(
    result: EntitlementResult, citation: Optional[str] = None
) -> str:
    """Render the computed result as deterministic markdown.

    Mirrors the (verified-correct) shape the LLM was producing, but generated
    by code so it never miscalculates and never truncates.
    """
    out: List[str] = [
        "Here is your entitlement, computed from the per-day rates in the policy.",
        "",
        "**Trip**",
    ]
    for leg in result.legs:
        out.append(f"- {leg.city} — Category {leg.category} — {leg.days} day(s)")

    for bt in result.band_totals:
        out += [
            "",
            f"**Band {bt.band}**",
            f"- With hotel bills (LA + BA): {_leg_clause(bt.with_bills_legs)} "
            f"→ **{_money(bt.with_bills_total)}**",
            f"- Own arrangement (DA): {_leg_clause(bt.own_legs)} "
            f"→ **{_money(bt.own_arrangement_total)}**",
        ]

    if result.missing_bands:
        out += [
            "",
            "_Bands not shown (their rates were not found in the retrieved "
            f"table): {', '.join(result.missing_bands)}._",
        ]

    footer = "Pick the scenario matching whether you have hotel bills."
    if citation:
        footer = f"Rates: ({citation}). " + footer
    out += ["", footer]
    return "\n".join(out)


# --------------------------------------------------------------------------
# Orchestration helper (LLM extract -> compute -> render)
# --------------------------------------------------------------------------
def try_entitlement_answer(
    query: str, context: str, citation: Optional[str] = None
) -> Optional[str]:
    """Full deterministic path. Returns rendered markdown, or None to fall back."""
    parsed = extract_entitlement_inputs(query, context)
    if parsed is None:
        return None
    legs, rates = parsed
    result = compute_entitlement(legs, rates)
    if not result.band_totals:  # nothing computable -> let the LLM try
        return None
    return render_entitlement(result, citation)
