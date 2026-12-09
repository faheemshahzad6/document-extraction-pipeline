"""Read receipts with the vision language model. Usage: extract.py --split test --reading A"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.generate.ar import batch_generate
from mlx_vlm.prompt_utils import apply_chat_template

from document_extraction_pipeline.data import letterbox, load_split
from document_extraction_pipeline.vlm import MODEL_ID, MODEL_REVISION, READINGS, parse_output

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--reading", default="A", choices=sorted(READINGS))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=700)
    args = ap.parse_args()

    rows = load_split(ROOT / "data" / "cord-v2" / "data", args.split)[: args.limit]
    out_path = ROOT / "results" / "readings" / f"{args.split}-{args.reading}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.open()}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(todo)} receipts to read, {len(done)} already done")
    if not todo:
        return

    cfg = READINGS[args.reading]
    model, processor = load(MODEL_ID, revision=MODEL_REVISION)
    prompt = apply_chat_template(processor, model.config, cfg["prompt"], num_images=1)
    tmp = Path(tempfile.mkdtemp())
    t_all = time.time()
    for start in range(0, len(todo), args.batch):
        chunk = todo[start : start + args.batch]
        paths = []
        for r in chunk:
            p = tmp / f"{r['id']}.png"
            letterbox(r["image_bytes"], cfg["inner"], cfg["canvas"]).save(p)
            paths.append(str(p))
        t = time.time()
        res = batch_generate(model, processor, images=paths, prompts=[prompt] * len(chunk),
                             max_tokens=args.max_tokens, greedy_sampling=True)
        secs = time.time() - t
        with out_path.open("a") as f:
            for r, text in zip(chunk, res.texts):
                parsed, ok = parse_output(text)
                f.write(json.dumps({"id": r["id"], "reading": args.reading, "raw": text, "parsed": parsed,
                                    "parsed_ok": ok, "batch_seconds": round(secs, 2),
                                    "batch_size": len(chunk)}, ensure_ascii=False) + "\n")
        print(f"{start + len(chunk)}/{len(todo)} batch {secs:.1f} s, peak {mx.get_peak_memory() / 1e9:.2f} GB",
              flush=True)
    meta_path = ROOT / "results" / "readings" / f"{args.split}-{args.reading}.meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"runs": []}
    meta.update({"model": MODEL_ID, "revision": MODEL_REVISION, "reading": args.reading,
                 "canvas": cfg["canvas"], "inner": cfg["inner"], "prompt": cfg["prompt"],
                 "decoding": "greedy", "max_tokens": args.max_tokens, "batch": args.batch})
    meta["runs"].append({"receipts": len(todo), "seconds": round(time.time() - t_all, 1),
                         "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2)})
    meta_path.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
