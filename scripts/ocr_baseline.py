"""OCR plus regular-expression baseline. Usage: ocr_baseline.py --split test"""

import argparse
import io
import json
import time
from pathlib import Path

from ocrmac import ocrmac
from PIL import Image

from document_extraction_pipeline.data import load_split
from document_extraction_pipeline.ocr_baseline import extract, group_lines

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    rows = load_split(ROOT / "data" / "cord-v2" / "data", args.split)[: args.limit]
    out = ROOT / "results" / "readings" / f"{args.split}-ocr.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["id"] for x in out.open()} if out.exists() else set()
    t0 = time.time()
    for r in rows:
        if r["id"] in done:
            continue
        im = Image.open(io.BytesIO(r["image_bytes"])).convert("RGB")
        t = time.time()
        words = ocrmac.OCR(im, recognition_level="accurate").recognize()
        lines = group_lines(words)
        with out.open("a") as f:
            f.write(json.dumps({"id": r["id"], "reading": "ocr", "lines": lines, "parsed": extract(lines),
                                "parsed_ok": True, "seconds": round(time.time() - t, 2)},
                               ensure_ascii=False) + "\n")
    n = sum(1 for _ in out.open())
    secs = sum(json.loads(x)["seconds"] for x in out.open())
    (out.parent / f"{args.split}-ocr.meta.json").write_text(json.dumps(
        {"engine": "Apple Vision through ocrmac, accurate level", "receipts": n, "seconds": round(secs, 1)}, indent=2))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
