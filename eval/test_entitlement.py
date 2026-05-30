"""
Unit tests for the deterministic entitlement calculator
(pipelines/entitlement.py).

Pure stdlib assertions — no pytest dependency. Covers the offline-verifiable
core: arithmetic, JSON parsing/validation, the intent gate and rendering.
(LLM extraction is not exercised here — it needs the live model; the design
fails closed so a bad extraction just falls back to the normal answer path.)

Run with:
    python eval/test_entitlement.py
"""
import os
import sys
from pathlib import Path

# Settings.__post_init__ requires CLUSTER_ENDPOINT at import time; these tests
# never touch Qdrant, so a dummy value lets the pure functions import offline.
os.environ.setdefault("CLUSTER_ENDPOINT", "http://localhost:6333")
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipelines.entitlement import (  # noqa: E402
    Leg,
    Rate,
    compute_entitlement,
    render_entitlement,
    looks_like_entitlement_calc,
    _coerce_int,
    _parse_payload,
)

_results: list[tuple[bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _results.append((ok, name))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok and detail:
        print(f"        {detail}")


# ---------------------------------------------------------------------------
# Arithmetic
# ---------------------------------------------------------------------------
def test_two_city_two_band() -> None:
    """3 days Mumbai (A) + 2 days Bangalore (A), bands 9/10 and 7/8."""
    legs = [Leg("Mumbai", "A", 3), Leg("Bangalore", "A", 2)]
    rates = [
        Rate("9/10", "A", la=4000, ba=1000, da=1500),
        Rate("7/8", "A", la=2500, ba=800, da=1200),
    ]
    res = compute_entitlement(legs, rates)
    by_band = {bt.band: bt for bt in res.band_totals}

    # 9/10: (4000+1000)=5000/day × 5 days; DA 1500 × 5
    check("9/10 with-bills = 25000", by_band["9/10"].with_bills_total == 25000,
          f"got {by_band['9/10'].with_bills_total}")
    check("9/10 own = 7500", by_band["9/10"].own_arrangement_total == 7500,
          f"got {by_band['9/10'].own_arrangement_total}")
    # 7/8: (2500+800)=3300/day × 5; DA 1200 × 5
    check("7/8 with-bills = 16500", by_band["7/8"].with_bills_total == 16500,
          f"got {by_band['7/8'].with_bills_total}")
    check("7/8 own = 6000", by_band["7/8"].own_arrangement_total == 6000,
          f"got {by_band['7/8'].own_arrangement_total}")
    # Per-leg breakdown is retained for rendering.
    check("9/10 first leg subtotal = 15000",
          by_band["9/10"].with_bills_legs[0].subtotal == 15000,
          f"got {by_band['9/10'].with_bills_legs[0].subtotal}")


def test_cross_category_total() -> None:
    """3 days Delhi (A) + 3 days Jaipur (B), band 9/10 — grader-verified 24750."""
    legs = [Leg("Delhi", "A", 3), Leg("Jaipur", "B", 3)]
    rates = [
        Rate("9/10", "A", la=4000, ba=1000, da=1500),
        Rate("9/10", "B", la=2500, ba=750, da=1000),
    ]
    res = compute_entitlement(legs, rates)
    bt = res.band_totals[0]
    # Delhi 5000×3=15000 + Jaipur 3250×3=9750 = 24750
    check("Delhi+Jaipur 9/10 with-bills = 24750", bt.with_bills_total == 24750,
          f"got {bt.with_bills_total}")
    check("Delhi+Jaipur 9/10 own = 7500", bt.own_arrangement_total == 7500,
          f"got {bt.own_arrangement_total}")


def test_missing_band_not_guessed() -> None:
    """A band missing a rate for a needed category is reported, never invented."""
    legs = [Leg("Delhi", "A", 2), Leg("Jaipur", "B", 2)]
    rates = [
        Rate("9/10", "A", la=4000, ba=1000, da=1500),
        Rate("9/10", "B", la=2500, ba=750, da=1000),
        Rate("5/6", "A", la=1800, ba=500, da=750),  # no category B row
    ]
    res = compute_entitlement(legs, rates)
    bands = {bt.band for bt in res.band_totals}
    check("5/6 excluded (missing cat B)", "5/6" not in bands, f"bands={bands}")
    check("5/6 reported in missing_bands", "5/6" in res.missing_bands,
          f"missing={res.missing_bands}")
    check("9/10 still computed", "9/10" in bands, f"bands={bands}")


# ---------------------------------------------------------------------------
# Parsing / validation
# ---------------------------------------------------------------------------
def test_coerce_int() -> None:
    check("coerce '4,000' -> 4000", _coerce_int("4,000") == 4000)
    check("coerce '4000' -> 4000", _coerce_int("4000") == 4000)
    check("coerce 4000 -> 4000", _coerce_int(4000) == 4000)
    check("coerce None -> None", _coerce_int(None) is None)
    check("coerce 'abc' -> None", _coerce_int("abc") is None)
    check("coerce True -> None", _coerce_int(True) is None)


def test_parse_valid() -> None:
    raw = """{
      "legs": [{"city": "Mumbai", "category": "A", "days": 3}],
      "rates": [{"band": "7/8", "category": "A", "la": 2500, "ba": 800, "da": 1200}]
    }"""
    parsed = _parse_payload(raw)
    check("valid payload parses", parsed is not None)
    if parsed:
        legs, rates = parsed
        check("1 leg parsed", len(legs) == 1 and legs[0].city == "Mumbai")
        check("1 rate parsed", len(rates) == 1 and rates[0].la == 2500)


def test_parse_strips_code_fence() -> None:
    raw = '```json\n{"legs":[{"city":"Pune","category":"A","days":4}],' \
          '"rates":[{"band":"9/10","category":"A","la":4000,"ba":1000,"da":1500}]}\n```'
    parsed = _parse_payload(raw)
    check("fenced JSON parses", parsed is not None)


def test_parse_drops_null_rate() -> None:
    """Foreign-style rows (no LA/BA) have null cells → dropped → None."""
    raw = """{
      "legs": [{"city": "Dubai", "category": "B", "days": 7}],
      "rates": [{"band": "9/10", "category": "B", "la": null, "ba": null, "da": 200}]
    }"""
    parsed = _parse_payload(raw)
    check("null-rate row dropped -> None (falls back)", parsed is None)


def test_parse_empty_is_none() -> None:
    check("empty legs/rates -> None", _parse_payload('{"legs":[],"rates":[]}') is None)
    check("garbage -> None", _parse_payload("not json") is None)


# ---------------------------------------------------------------------------
# Intent gate
# ---------------------------------------------------------------------------
def test_intent_gate() -> None:
    yes = [
        "How much would be my entitlement for 3 days in Mumbai and 2 days in Bangalore",
        "I'm going to Pune for 4 days, staying in a hotel. How much can I claim?",
        "3 days in Delhi then 3 days in Jaipur. What's my total entitlement?",
        "week-long client trip to Dubai, what daily allowance",  # gate yes; extraction falls back
    ]
    no = [
        "Can i travel to jaipur by flight",
        "Am i entitled for cab in chennai",
        "Can i pay for hotel and get reimbursed",
        "What city category is Mumbai?",
    ]
    for q in yes:
        check(f"gate TRUE: {q[:40]!r}", looks_like_entitlement_calc(q) is True)
    for q in no:
        check(f"gate FALSE: {q[:40]!r}", looks_like_entitlement_calc(q) is False)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def test_render() -> None:
    legs = [Leg("Mumbai", "A", 3), Leg("Bangalore", "A", 2)]
    rates = [Rate("7/8", "A", la=2500, ba=800, da=1200)]
    md = render_entitlement(compute_entitlement(legs, rates),
                            citation="domestic travel.pdf, p.1")
    check("render shows band", "Band 7/8" in md)
    check("render shows with-bills total", "Rs.16,500" in md)
    check("render shows own total", "Rs.6,000" in md)
    check("render shows citation", "domestic travel.pdf, p.1" in md)
    check("render shows per-leg math", "Mumbai Rs.3,300 × 3 = Rs.9,900" in md)


def main() -> int:
    for fn in (
        test_two_city_two_band,
        test_cross_category_total,
        test_missing_band_not_guessed,
        test_coerce_int,
        test_parse_valid,
        test_parse_strips_code_fence,
        test_parse_drops_null_rate,
        test_parse_empty_is_none,
        test_intent_gate,
        test_render,
    ):
        fn()
    passed = sum(1 for ok, _ in _results if ok)
    total = len(_results)
    print()
    print(f"{passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
