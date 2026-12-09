"""Load CORD v2 receipts and turn their labels into the schema's gold values."""

import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image

SPLIT_FILES = {
    "test": "test-00000-of-00001-9c204eb3f4e11791.parquet",
    "validation": "validation-00000-of-00001-cc3c5779fe22e8ca.parquet",
}
GOLD_MAP = {
    "subtotal": ("sub_total", "subtotal_price"),
    "tax": ("sub_total", "tax_price"),
    "service": ("sub_total", "service_price"),
    "discount": ("sub_total", "discount_price"),
    "total": ("total", "total_price"),
    "cash": ("total", "cashprice"),
    "change": ("total", "changeprice"),
    "card": ("total", "creditcardprice"),
}


def gold_from_parse(gt_parse: dict) -> dict:
    """Gold values per field. A field labelled twice keeps both values as a list."""
    gold = {}
    for field, (section, key) in GOLD_MAP.items():
        sec = gt_parse.get(section)
        gold[field] = sec.get(key) if isinstance(sec, dict) else None
    menu = gt_parse.get("menu", [])
    menu = [menu] if isinstance(menu, dict) else menu
    items = []
    for it in menu:
        name = it.get("nm")
        items.append({
            "name": " ".join(name) if isinstance(name, list) else name,
            "count": it.get("cnt"),
            "price": it.get("price"),
        })
    gold["items"] = items
    return gold


def load_split(data_dir: Path, split: str) -> list[dict]:
    df = pd.read_parquet(data_dir / SPLIT_FILES[split])
    rows = []
    for i, (img, gt) in enumerate(zip(df.image, df.ground_truth)):
        rows.append({
            "id": f"{split}-{i:03d}",
            "image_bytes": img["bytes"],
            "gold": gold_from_parse(json.loads(gt)["gt_parse"]),
        })
    return rows


def letterbox(image_bytes: bytes, inner: tuple[int, int], canvas: tuple[int, int]) -> Image.Image:
    """Shrink the receipt to fit `inner` and centre it on a white `canvas`, so batches share one shape."""
    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    im.thumbnail(inner)
    out = Image.new("RGB", canvas, "white")
    out.paste(im, ((canvas[0] - im.width) // 2, (canvas[1] - im.height) // 2))
    return out
