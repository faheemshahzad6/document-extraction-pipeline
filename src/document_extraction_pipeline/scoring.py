"""Field-level scoring, agreement between two readings, and review-routing policies."""

from collections import Counter

from . import FIELDS
from .normalize import amount_key, name_key
from .rules import field_status

UNITS = FIELDS + ["items"]


def _gold_keys(gold, field) -> set:
    values = gold if isinstance(gold, list) else [gold]
    return {amount_key(g, field) for g in values if g is not None}


def _price_list(items) -> list:
    return sorted((amount_key(it.get("price")) for it in items), key=lambda x: (x is None, x or 0))


def unit_correct(field: str, gold: dict, pred: dict) -> bool | None:
    """True or False for a scored unit, None when gold and prediction are both empty."""
    if field == "items":
        g, p = gold.get("items", []), pred.get("items", [])
        if not g and not p:
            return None
        return _price_list(g) == _price_list(p)
    g = gold.get(field)
    p = pred.get(field)
    if g is None and amount_key(p, field) is None:
        return None
    if g is None:
        return False
    return amount_key(p, field) in _gold_keys(g, field)


def units_agree(field: str, a: dict, b: dict) -> bool:
    if field == "items":
        return _price_list(a.get("items", [])) == _price_list(b.get("items", []))
    return amount_key(a.get(field), field) == amount_key(b.get(field), field)


def item_scores(gold_items: list, pred_items: list) -> dict:
    """Multiset matches of item prices, and of (name, price) pairs."""
    gp = Counter(amount_key(i.get("price")) for i in gold_items)
    pp = Counter(amount_key(i.get("price")) for i in pred_items)
    gn = Counter((name_key(i.get("name")), amount_key(i.get("price"))) for i in gold_items)
    pn = Counter((name_key(i.get("name")), amount_key(i.get("price"))) for i in pred_items)
    return {
        "gold": len(gold_items), "pred": len(pred_items),
        "price_match": sum((gp & pp).values()), "name_price_match": sum((gn & pn).values()),
    }


POLICIES = {
    "accept_all": "Accept every field of one reading",
    "agreement_only": "Accept when two readings agree",
    "rules_only": "Accept unless a rule failed",
    "rules_and_agreement": "Accept when no rule failed and two readings agree",
    "confirmed_and_agreement": "Accept only when a rule confirmed it and two readings agree",
}


def accept(policy: str, status: str, agree: bool) -> bool:
    if policy == "accept_all":
        return True
    if policy == "agreement_only":
        return agree
    if policy == "rules_only":
        return status != "failed"
    if policy == "rules_and_agreement":
        return status != "failed" and agree
    if policy == "confirmed_and_agreement":
        return status == "passed" and agree
    raise ValueError(policy)


def unit_rows(golds: dict, reads_a: dict, reads_b: dict | None) -> list[dict]:
    """One row per scored unit (receipt, field) with correctness, rule status and agreement."""
    rows = []
    for rid, gold in golds.items():
        a = reads_a.get(rid, {})
        b = reads_b.get(rid, {}) if reads_b is not None else None
        status = field_status(a, UNITS)
        for f in UNITS:
            c = unit_correct(f, gold, a)
            if c is None:
                continue
            rows.append({
                "id": rid, "field": f, "correct": c, "status": status[f],
                "agree": units_agree(f, a, b) if b is not None else True,
            })
    return rows


def policy_summary(rows: list[dict], policy: str) -> dict:
    n = len(rows)
    acc = [r for r in rows if accept(policy, r["status"], r["agree"])]
    wrong_total = sum(not r["correct"] for r in rows)
    wrong_accepted = sum(not r["correct"] for r in acc)
    return {
        "policy": policy, "units": n, "accepted": len(acc), "sent_to_review": n - len(acc),
        "review_rate": (n - len(acc)) / n if n else 0.0,
        "accepted_correct": len(acc) - wrong_accepted,
        "accepted_accuracy": (len(acc) - wrong_accepted) / len(acc) if acc else None,
        "errors_total": wrong_total, "errors_let_through": wrong_accepted,
        "errors_caught_share": (wrong_total - wrong_accepted) / wrong_total if wrong_total else None,
        "correct_sent_to_review": sum(r["correct"] for r in rows) - (len(acc) - wrong_accepted),
    }


def per_field_accuracy(rows: list[dict]) -> dict:
    out = {}
    for f in UNITS:
        fr = [r for r in rows if r["field"] == f]
        if fr:
            out[f] = {"units": len(fr), "correct": sum(r["correct"] for r in fr),
                      "accuracy": sum(r["correct"] for r in fr) / len(fr)}
    return out
