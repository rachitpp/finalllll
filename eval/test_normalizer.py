"""
Unit tests for retrieval.normalizer.

Pure stdlib assertions — no pytest dependency. Run with:
    python eval/test_normalizer.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.normalizer import normalize_query

CASES = [
    # City nicknames
    ("can i travel to jaipur by flight",
     "can i travel to Jaipur by air travel"),
    ("am i entitled for cab in chennai",
     "am i entitled for App-based Cab in Chennai"),
    ("can i take rental cab in banglore",
     "can i take App-based Cab in Bangalore"),
    ("Hoq muxh qouls be my entitlement for 3 days in mumbai and 2 days in banglore ?",
     "Hoq muxh qouls be my entitlement for 3 days in Mumbai and 2 days in Bangalore ?"),
    ("trip from blr to bombay",
     "trip from Bengaluru to Mumbai"),
    ("hyd office meals",
     "Hyderabad office boarding"),

    # Glossary expansions
    ("can i pay for hotel and get reimbursed",
     "can i pay for lodging and get reimbursed"),
    ("food allowance per day",
     "boarding allowance daily allowance"),

    # Preserve already-formal queries
    ("What is the lodging allowance for Band 8 in Mumbai?",
     "What is the lodging allowance for Band 8 in Mumbai?"),

    # Don't mangle policy terms that already match
    ("Air travel allowance for Bangalore",
     "Air travel allowance for Bangalore"),
]


def main() -> int:
    fails = 0
    for inp, expected in CASES:
        got = normalize_query(inp)
        ok = got == expected
        marker = "PASS" if ok else "FAIL"
        print(f"[{marker}] {inp!r}")
        if not ok:
            print(f"        expected: {expected!r}")
            print(f"        got:      {got!r}")
            fails += 1
    print()
    print(f"{len(CASES) - fails}/{len(CASES)} passed")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
