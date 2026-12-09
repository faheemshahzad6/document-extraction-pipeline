"""Score the readings of one split and the routing policies. Usage: evaluate.py --split test"""

import argparse
import json
from collections import Counter
from pathlib import Path

from document_extraction_pipeline.data import load_split
from document_extraction_pipeline.ocr_baseline import extract as ocr_extract
from document_extraction_pipeline.rules import check
from document_extraction_pipeline.scoring import (
    POLICIES,
    UNITS,
    accept,
    item_scores,
    per_field_accuracy,
    policy_summary,
    unit_rows,
)
from document_extraction_pipeline.vlm import parse_output

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> dict:
    """Readings by id. Answers and OCR lines are parsed again here, so a parser fix reaches every score."""
    if not path.exists():
        return {}
    out = {}
    for d in map(json.loads, path.open()):
        if "raw" in d and d.get("reading") in ("A", "B"):
            d["parsed"], d["parsed_ok"] = parse_output(d["raw"])
        elif d.get("reading") == "ocr":
            d["parsed"] = ocr_extract(d["lines"])
        out[d["id"]] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    rows = load_split(ROOT / "data" / "cord-v2" / "data", args.split)
    rd = ROOT / "results" / "readings"
    ra, rb, ro = (read_jsonl(rd / f"{args.split}-{x}.jsonl") for x in ("A", "B", "ocr"))
    ids = [r["id"] for r in rows if r["id"] in ra and r["id"] in rb]
    golds = {r["id"]: r["gold"] for r in rows if r["id"] in ids}
    pa = {i: ra[i]["parsed"] for i in ids}
    pb = {i: rb[i]["parsed"] for i in ids}

    out = {"split": args.split, "receipts": len(ids),
           "parsed_ok": {"A": sum(ra[i]["parsed_ok"] for i in ids), "B": sum(rb[i]["parsed_ok"] for i in ids)}}

    rows_a = unit_rows(golds, pa, pb)
    out["units"] = len(rows_a)
    out["units_by_field"] = dict(Counter(r["field"] for r in rows_a))
    out["accuracy"] = {"vlm_reading_A": per_field_accuracy(rows_a),
                       "vlm_reading_B": per_field_accuracy(unit_rows(golds, pb, None))}
    if all(i in ro for i in ids):
        po = {i: ro[i]["parsed"] for i in ids}
        rows_o = unit_rows(golds, po, None)
        out["accuracy"]["ocr_regex"] = per_field_accuracy(rows_o)
        out["ocr_regex_overall"] = {"units": len(rows_o), "correct": sum(r["correct"] for r in rows_o)}
    for key, rws in (("vlm_reading_A", rows_a),):
        out[f"{key}_overall"] = {"units": len(rws), "correct": sum(r["correct"] for r in rws)}
    out["vlm_reading_B_overall"] = {
        "correct": sum(r["correct"] for r in unit_rows(golds, pb, None)),
        "units": len(unit_rows(golds, pb, None))}

    out["policies"] = {p: policy_summary(rows_a, p) for p in POLICIES}
    out["policy_names"] = POLICIES

    # How the checks behave on the gold labels themselves: a rule that fails there is a false alarm.
    gold_fail, gold_apply, pred_fail, pred_apply = Counter(), Counter(), Counter(), Counter()
    for i in ids:
        # A field labelled twice is checked with its first value.
        first = {k: (v[0] if isinstance(v, list) and k != "items" else v) for k, v in golds[i].items()}
        for r in check(first):
            gold_apply[r["rule"]] += 1
            gold_fail[r["rule"]] += not r["ok"]
        for r in check(pa[i]):
            pred_apply[r["rule"]] += 1
            pred_fail[r["rule"]] += not r["ok"]
    out["rules_on_gold"] = {k: {"applied": gold_apply[k], "failed": gold_fail[k]} for k in gold_apply}
    out["rules_on_reading_A"] = {k: {"applied": pred_apply[k], "failed": pred_fail[k]} for k in pred_apply}

    items = Counter()
    for i in ids:
        items.update(item_scores(golds[i]["items"], pa[i]["items"]))
    out["line_items_reading_A"] = dict(items)

    # The wrong fields the design policy lets through, by field and by kind of mistake.
    through = Counter()
    for r in rows_a:
        if r["correct"] or not accept("rules_and_agreement", r["status"], r["agree"]):
            continue
        f = r["field"]
        if f == "items":
            kind = "wrong value"
        elif golds[r["id"]][f] is None:
            kind = "filled in where the label has none"
        elif pa[r["id"]].get(f) is None:
            kind = "left empty"
        else:
            kind = "wrong value"
        through[(f, kind)] += 1
    out["let_through_rules_and_agreement"] = [{"field": f, "kind": k, "units": n}
                                              for (f, k), n in through.most_common()]

    status_counts = Counter((r["status"], r["agree"], r["correct"]) for r in rows_a)
    out["breakdown"] = [{"rule_status": s, "readings_agree": a, "correct": c, "units": n}
                        for (s, a, c), n in sorted(status_counts.items())]
    out["fields"] = UNITS
    (ROOT / "results" / f"eval-{args.split}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("receipts", "units", "parsed_ok", "vlm_reading_A_overall",
                                           "vlm_reading_B_overall")}, indent=1))
    for p, s in out["policies"].items():
        print(f"{p:26s} review {s['review_rate']:.3f} acc {s['accepted_accuracy']} "
              f"through {s['errors_let_through']}/{s['errors_total']}")


if __name__ == "__main__":
    main()
