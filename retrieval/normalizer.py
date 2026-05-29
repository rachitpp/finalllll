"""
Deterministic query normalization.

Runs BEFORE memory-rewrite, routing, decomposition and retrieval. Replaces
informal city nicknames and casual vocabulary with the canonical terms used
by HR / travel policy documents, so the primary BM25 pass and the router's
embedding lookup both see policy-shaped text.

Pure regex + dict. No LLM. Adds ~0 ms of latency.

Single-pass alternation is used for the glossary so replacements never cascade
into one another (e.g. "by flight" must become "by air travel", not "air
travel travel").

City names match the spelling used in domestic_travel.pdf (verified against
clause 'Category A/B/C' classification list).
"""
import re

_CITY_MAP = {
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "blr": "Bengaluru",
    "bangalore": "Bangalore",
    "bengaluru": "Bangalore",
    "blore": "Bangalore",
    "banglore": "Bangalore",
    "del": "Delhi",
    "ncr": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
    "kol": "Calcutta",
    "calcutta": "Calcutta",
    "kolkata": "Calcutta",
    "chennai": "Chennai",
    "madras": "Chennai",
    "jaipur": "Jaipur",
    "jpr": "Jaipur",
    "ahd": "Ahmedabad",
    "ahmedabad": "Ahmedabad",
}

# Order independent — the regex below sorts by length so longer multi-word
# keys are matched before their single-word constituents.
_GLOSSARY = {
    "by air":     "air travel",
    "rental cab": "App-based Cab",
    "per day":    "daily allowance",
    "flight":     "air travel",
    "plane":      "air travel",
    "hotel":      "lodging",
    "food":       "boarding",
    "meals":      "boarding",
    "meal":       "boarding",
    "cab":        "App-based Cab",
    "taxi":       "App-based Cab",
}

_CITY_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _CITY_MAP) + r")\b",
    flags=re.IGNORECASE,
)

_GLOSSARY_RE = re.compile(
    r"\b(" + "|".join(
        re.escape(k) for k in sorted(_GLOSSARY, key=lambda s: -len(s))
    ) + r")\b",
    flags=re.IGNORECASE,
)


def normalize_query(q: str) -> str:
    """Apply city-name and glossary normalizations in a single pass each.

    re.sub scans the input once and does not re-scan its replacements, so
    output tokens like 'air travel' or 'App-based Cab' cannot trigger
    follow-on substitutions even though they contain glossary keywords.
    """
    q = _CITY_RE.sub(lambda m: _CITY_MAP[m.group(1).lower()], q)
    q = _GLOSSARY_RE.sub(lambda m: _GLOSSARY[m.group(1).lower()], q)
    return q
