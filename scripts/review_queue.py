"""Write the review queue for one split: every field the routing policy does not auto-accept.

Usage: review_queue.py --split test --policy rules_and_agreement
"""

import argparse
import csv
import json
from pathlib import Path

from document_extraction_pipeline.data import load_split
from document_extraction_pipeline.rules import check
from document_extraction_pipeline.scoring import UNITS, accept, unit_rows
from document_extraction_pipeline.vlm import parse_output

ROOT = Path(__file__).resolve().parents[1]


def show(rec: dict, field: str) -> str:
    if field == "items":
        return "; ".join(f"{i.get('name')} = {i.get('price')}" for i in rec.get("items", []))
    v = rec.get(field)
    return "" if v is None else json.dumps(v, ensure_ascii=False) if isinstance(v, list) else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--policy", default="rules_and_agreement")
    args = ap.parse_args()
    golds = {r["id"]: r["gold"] for r in load_split(ROOT / "data" / "cord-v2" / "data", args.split)}
    rd = ROOT / "results" / "readings"
    reads = {}
    for x in ("A", "B"):
        reads[x] = {d["id"]: parse_output(d["raw"])[0] for d in map(json.loads, (rd / f"{args.split}-{x}.jsonl").open())}
    ids = [i for i in golds if i in reads["A"] and i in reads["B"]]
    rows = unit_rows({i: golds[i] for i in ids}, reads["A"], reads["B"])
    out = ROOT / "results" / f"review-queue-{args.split}.csv"
    n = 0
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["receipt", "field", "reading_a", "reading_b", "rule_status", "failed_rules",
                    "readings_agree", "label_in_dataset", "reading_a_correct"])
        for r in rows:
            if accept(args.policy, r["status"], r["agree"]):
                continue
            a, b = reads["A"][r["id"]], reads["B"][r["id"]]
            failed = [c["rule"] for c in check(a) if not c["ok"] and r["field"] in c["fields"]]
            w.writerow([r["id"], r["field"], show(a, r["field"]), show(b, r["field"]), r["status"],
                        " ".join(failed), r["agree"], show(golds[r["id"]], r["field"]), r["correct"]])
            n += 1
    print(f"{n} fields in the review queue, of {len(rows)} scored fields ({len(UNITS)} kinds)")


if __name__ == "__main__":
    main()
