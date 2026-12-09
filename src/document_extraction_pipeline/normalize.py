"""Turn printed amounts and names into comparable values."""

import re

_DIGITS = re.compile(r"\d")


def parse_amount(text) -> int | None:
    """Parse a printed amount to whole currency units.

    Receipts print 28.000, 28,000, 28000, 28.000,00 or 2.00. A separator followed by exactly
    two final digits is a decimal part; every other separator groups thousands.
    """
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return round(text)
    s = str(text).strip()
    if not _DIGITS.search(s):
        return None
    s = re.sub(r"[^\d.,\-]", "", s)
    negative = s.startswith("-")
    s = s.lstrip("-")
    m = re.match(r"^(.*?)[.,](\d{2})$", s)
    if m and m.group(1):
        whole = re.sub(r"[.,]", "", m.group(1))
    else:
        whole = re.sub(r"[.,]", "", s)
    if not whole:
        return None
    value = int(whole)
    return -value if negative else value


def amount_key(text, field: str | None = None) -> int | None:
    """Comparable amount; discounts are compared without sign because receipts print both."""
    v = parse_amount(text)
    if v is not None and field == "discount":
        v = abs(v)
    return v


def name_key(text) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip().lower()
