"""Second baseline: OCR words grouped into printed lines, then keyword rules and regular expressions."""

import re

AMOUNT = re.compile(r"(?<![A-Za-z\d])-?\d[\d.,]*\d|(?<![A-Za-z\d])\d")
KEYWORDS = {
    "subtotal": re.compile(r"\bsub\s*-?\s*total\b|\bsubttl\b", re.IGNORECASE),
    "tax": re.compile(r"\b(tax|pb1|ppn|pajak|vat)\b", re.IGNORECASE),
    "service": re.compile(r"\b(service|svc|serv\.?|s\.?charge)\b", re.IGNORECASE),
    "discount": re.compile(r"\b(disc|discount|diskon|potongan)\b", re.IGNORECASE),
    "total": re.compile(r"\b(grand\s*total|total|jumlah|ttl)\b", re.IGNORECASE),
    "cash": re.compile(r"\b(cash|tunai)\b", re.IGNORECASE),
    "change": re.compile(r"\b(change|kembali|kembalian)\b", re.IGNORECASE),
    "card": re.compile(r"\b(card|debit|credit|visa|master|edc|bca|mandiri)\b", re.IGNORECASE),
}
NOT_TOTAL = re.compile(r"sub\s*-?\s*total|qty|item|quantity", re.IGNORECASE)


def group_lines(words: list[tuple[str, float, list[float]]]) -> list[str]:
    """Words with Vision boxes (x, y, w, h; origin bottom left) to lines, top to bottom."""
    placed = []
    for text, _conf, (x, y, w, h) in words:
        yc = y + h / 2
        for line in placed:
            if abs(line["yc"] - yc) < 0.5 * max(h, line["h"]):
                line["words"].append((x, text))
                break
        else:
            placed.append({"yc": yc, "h": h, "words": [(x, text)]})
    placed.sort(key=lambda line: -line["yc"])
    return [" ".join(t for _, t in sorted(line["words"])) for line in placed]


def last_amount(line: str) -> str | None:
    found = AMOUNT.findall(line)
    return found[-1] if found else None


def extract(lines: list[str]) -> dict:
    rec = {f: None for f in KEYWORDS}
    first_money_line = None
    for n, line in enumerate(lines):
        for field, pat in KEYWORDS.items():
            if rec[field] is not None or not pat.search(line):
                continue
            if field == "total" and NOT_TOTAL.search(line):
                continue
            value = last_amount(line)
            if value is not None:
                rec[field] = value
                if first_money_line is None:
                    first_money_line = n
    items = []
    for line in lines[: first_money_line if first_money_line is not None else len(lines)]:
        m = re.match(r"^\s*(\d{1,2})?\s*[xX]?\s*(.*?[A-Za-z].*?)\s+(-?\d[\d.,]*\d)\s*$", line)
        if m:
            items.append({"name": m.group(2), "count": m.group(1), "price": m.group(3)})
    rec["items"] = items
    return rec
