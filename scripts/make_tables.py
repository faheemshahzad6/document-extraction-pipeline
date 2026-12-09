"""Write the README results tables from results/eval-test.json and the readings' run files."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELD_NAMES = {"subtotal": "Subtotal", "tax": "Tax", "service": "Service charge", "discount": "Discount",
               "total": "Total", "cash": "Cash paid", "change": "Change", "card": "Card payment",
               "items": "Line items (all prices on the receipt)"}


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def build(ev: dict, meta: dict) -> str:
    parts = []
    ocr, a, b = ev["ocr_regex_overall"], ev["vlm_reading_A_overall"], ev["vlm_reading_B_overall"]
    parts.append(f"Test split: {ev['receipts']} receipts, {ev['units']} scored fields for the model's first reading. "
                 "A field counts when the label or the reading has a value, so each reader is scored on a "
                 "slightly different number of fields; a value filled in where the label has none counts as wrong.")
    parts.append(table(["Reader", "Fields scored", "Correct", "Accuracy"], [
        ["OCR plus keyword rules (baseline)", str(ocr["units"]), str(ocr["correct"]), pct(ocr["correct"] / ocr["units"])],
        ["Vision language model, reading A", str(a["units"]), str(a["correct"]), pct(a["correct"] / a["units"])],
        ["Vision language model, reading B", str(b["units"]), str(b["correct"]), pct(b["correct"] / b["units"])],
    ]))
    rows = []
    for p, s in ev["policies"].items():
        rows.append([ev["policy_names"][p], f"{s['sent_to_review']} ({pct(s['review_rate'])})",
                     f"{s['accepted_correct']} of {s['accepted']} ({pct(s['accepted_accuracy'])})",
                     f"{s['errors_let_through']} of {s['errors_total']}", pct(s["errors_caught_share"]),
                     str(s["correct_sent_to_review"])])
    parts.append("Routing the fields of reading A. A field sent to review is checked by a person; the rest pass "
                 "unchecked.")
    parts.append(table(["Policy", "Fields sent to review", "Auto-accepted fields that are right",
                        "Wrong fields let through", "Wrong fields caught", "Right fields sent to review"], rows))
    fa, fb = ev["accuracy"]["vlm_reading_A"], ev["accuracy"].get("ocr_regex", {})
    rows = []
    for f in ev["fields"]:
        if f in fa:
            o = fb.get(f)
            rows.append([FIELD_NAMES[f], str(fa[f]["units"]), pct(fa[f]["accuracy"]),
                         pct(o["accuracy"]) if o else "n/a"])
    parts.append("Accuracy per field. A field counts when the label or the reading has a value.")
    parts.append(table(["Field", "Fields scored (reading A)", "Model, reading A", "OCR plus keyword rules"], rows))
    lt = ev["let_through_rules_and_agreement"]
    parts.append(f"The {sum(x['units'] for x in lt)} wrong fields that passed both checks, by field and kind of mistake.")
    parts.append(table(["Field", "Mistake", "Fields"],
                       [[FIELD_NAMES[x["field"]], x["kind"], str(x["units"])] for x in lt]))
    li = ev["line_items_reading_A"]
    parts.append(
        f"Line items, reading A: {li['gold']} labelled items, {li['pred']} read; {li['price_match']} prices "
        f"matched a labelled price and {li['name_price_match']} matched both name and price exactly.")
    rows = [[k, str(v["applied"]), str(v["failed"]), str(ev["rules_on_reading_A"].get(k, {}).get("failed", 0)),
             str(ev["rules_on_reading_A"].get(k, {}).get("applied", 0))]
            for k, v in sorted(ev["rules_on_gold"].items())]
    parts.append("How often each rule fails on the dataset's own labels (a false alarm, since the labels are "
                 "taken as right) and on reading A.")
    parts.append(table(["Rule", "Applies to labels", "Fails on labels", "Fails on reading A",
                        "Applies to reading A"], rows))
    rows = []
    for name, m in meta.items():
        run = m["runs"][-1] if "runs" in m else m
        rows.append([name, str(run["receipts"]), f"{run['seconds'] / 60:.1f} min",
                     f"{run['seconds'] / run['receipts']:.1f} s", f"{run.get('peak_memory_gb', 'n/a')} GB"
                     if run.get("peak_memory_gb") else "n/a"])
    parts.append("Run time on a shared Apple M3 Max laptop (the GPU was also running other jobs).")
    parts.append(table(["Stage", "Receipts", "Wall-clock", "Per receipt", "Peak memory"], rows))
    return "\n\n".join(parts)


def main():
    ev = json.loads((ROOT / "results" / "eval-test.json").read_text())
    rd = ROOT / "results" / "readings"
    meta = {}
    for x, label in (("A", "Model reading A"), ("B", "Model reading B")):
        # Time comes from the batches themselves, so a run that was stopped and resumed is fully counted.
        lines = [json.loads(x) for x in (rd / f"test-{x}.jsonl").open()]
        m = json.loads((rd / f"test-{x}.meta.json").read_text())
        meta[label] = {"receipts": len(lines),
                       "seconds": sum(d["batch_seconds"] / d["batch_size"] for d in lines),
                       "peak_memory_gb": max(r["peak_memory_gb"] for r in m["runs"])}
    ocr_meta = rd / "test-ocr.meta.json"
    if ocr_meta.exists():
        meta["OCR plus keyword rules"] = json.loads(ocr_meta.read_text())
    md = build(ev, meta)
    readme = ROOT / "README.md"
    text = readme.read_text()
    new = re.sub(r"<!-- results:start -->.*<!-- results:end -->",
                 "<!-- results:start -->\n" + md + "\n<!-- results:end -->", text, flags=re.DOTALL)
    readme.write_text(new)
    print(md)


if __name__ == "__main__":
    main()
