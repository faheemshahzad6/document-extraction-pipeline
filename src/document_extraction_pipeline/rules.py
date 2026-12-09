"""Business-rule checks on one extracted receipt, and what they say about each field."""

import re

from . import FIELDS
from .normalize import amount_key

AMOUNT_TEXT = re.compile(r"^\s*(rp\.?|idr)?\s*[-@]?\s*(rp\.?)?\s*\d[\d.,]*\s*$", re.IGNORECASE)

TOLERANCE = 0.005  # half a percent, at least one unit: covers rounding on printed totals


def close(a: int, b: int) -> bool:
    return abs(a - b) <= max(1, TOLERANCE * max(abs(a), abs(b)))


def check(rec: dict) -> list[dict]:
    """Return every rule that applies, with the fields it involves and whether it held."""
    v = {f: amount_key(rec.get(f), f) for f in FIELDS}
    raw = {f: rec.get(f) for f in FIELDS}
    out = []

    for f in FIELDS:  # an amount must read as an amount, not as words with a number in them
        if raw[f] not in (None, "") and not AMOUNT_TEXT.match(str(raw[f])):
            out.append({"rule": "format", "fields": [f], "ok": False})

    prices = [amount_key(it.get("price")) for it in rec.get("items", [])]
    priced = [p for p in prices if p is not None]
    targets = [f for f in ("subtotal", "total") if v[f] is not None]
    if priced and targets:
        # Line prices sum to the subtotal, or to the total when they are printed with tax included.
        hit = [f for f in targets if close(sum(priced), v[f])]
        out.append({"rule": "items_sum", "fields": ["items"] + (hit[:1] or targets), "ok": bool(hit)})

    if v["total"] is not None and v["subtotal"] is not None:
        expected = v["subtotal"] + (v["tax"] or 0) + (v["service"] or 0) - (v["discount"] or 0)
        involved = ["total", "subtotal"] + [f for f in ("tax", "service", "discount") if v[f] is not None]
        out.append({"rule": "total_sum", "fields": involved, "ok": close(expected, v["total"])})

    if v["cash"] is not None and v["change"] is not None and v["total"] is not None:
        out.append({"rule": "change", "fields": ["cash", "change", "total"],
                    "ok": close(v["cash"] - v["total"], v["change"])})

    if v["card"] is not None and v["total"] is not None:
        out.append({"rule": "card_total", "fields": ["card", "total"], "ok": close(v["card"], v["total"])})

    if v["tax"] is not None and v["total"] is not None:
        out.append({"rule": "tax_share", "fields": ["tax"], "ok": 0 <= v["tax"] <= 0.25 * v["total"]})
    return out


def field_status(rec: dict, fields: list[str]) -> dict:
    """Per field: 'failed' if any rule it is part of failed, 'passed' if at least one held and none
    failed, 'unchecked' if no rule touched it. A failed rule blames every field it involves."""
    status = {f: "unchecked" for f in fields}
    for r in check(rec):
        for f in r["fields"]:
            if f not in status:
                continue
            if not r["ok"]:
                status[f] = "failed"
            elif status[f] != "failed":
                status[f] = "passed"
    return status
