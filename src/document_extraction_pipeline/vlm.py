"""Two readings of each receipt with an open-weight vision language model through MLX."""

import json
import re

from pydantic import ValidationError

from .schema import Receipt

MODEL_ID = "mlx-community/Qwen3-VL-8B-Instruct-4bit"
MODEL_REVISION = "defcdea7cc7a4b0858fea563cbbce171d328e457"

# Reading A: whole receipt as large as the canvas allows. Reading B: smaller scale, other wording and order.
READINGS = {
    "A": {
        "inner": (768, 1024), "canvas": (768, 1024),
        "prompt": (
            "Read this shop receipt and fill in the fields. Copy every amount exactly as printed. "
            "Use null for a field that is not printed on the receipt; do not calculate missing values. "
            "Fields: subtotal, tax, service (service charge), discount, total (amount to pay), "
            "cash (cash paid), change, card (amount paid by card), items (each line item with name, "
            "count and price as printed). Answer with one line of compact JSON only, with keys "
            '{"subtotal","tax","service","discount","total","cash","change","card","items":[{"name","count","price"}]}.'
        ),
    },
    "B": {
        "inner": (672, 896), "canvas": (768, 1024),
        "prompt": (
            "This image is a receipt. Transcribe its purchased lines and payment figures into a single "
            "JSON object. Its first key is items: a list of objects with name, count and price, exactly "
            "as written. Its other keys are card (paid by card), change (money returned), cash (money "
            "handed over), total (the final amount due), discount, service (service charge), tax and "
            "subtotal. Write numbers as they appear on the paper and write null when the receipt does "
            "not show a value. Output that one object as compact JSON on one line and nothing else."
        ),
    },
}


def _first_object(text: str) -> dict | None:
    """The first JSON object in the answer. A bare list of items just before it becomes its items."""
    dec = json.JSONDecoder()
    values, pos = [], 0
    while pos < len(text):
        m = re.compile(r"[\[{]").search(text, pos)
        if not m:
            break
        try:
            val, end = dec.raw_decode(text, m.start())
        except json.JSONDecodeError:
            pos = m.start() + 1
            continue
        values.append(val)
        pos = end
    for k, val in enumerate(values):
        if isinstance(val, dict):
            if "items" not in val and k > 0 and isinstance(values[k - 1], list):
                val["items"] = values[k - 1]
            return val
    return None


def parse_output(text: str) -> tuple[dict, bool]:
    """Pull the JSON object out of the model's answer and validate it against the schema."""
    data = _first_object(text)
    if data is None:
        return Receipt().model_dump(), False
    try:
        if isinstance(data.get("items"), list):
            data["items"] = [i for i in data["items"] if isinstance(i, dict)]
        for k, v in list(data.items()):
            if k != "items" and v is not None and not isinstance(v, str):
                data[k] = str(v)
        for it in data.get("items", []):
            for k, v in list(it.items()):
                if v is not None and not isinstance(v, str):
                    it[k] = str(v)
        return Receipt.model_validate(data).model_dump(), True
    except (json.JSONDecodeError, ValidationError, AttributeError, TypeError):
        return Receipt().model_dump(), False
