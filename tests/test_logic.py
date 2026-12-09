from document_extraction_pipeline.data import gold_from_parse
from document_extraction_pipeline.normalize import amount_key, parse_amount
from document_extraction_pipeline.ocr_baseline import extract, group_lines
from document_extraction_pipeline.rules import check, field_status
from document_extraction_pipeline.scoring import accept, policy_summary, unit_correct, units_agree
from document_extraction_pipeline.vlm import parse_output


def test_parse_amount_formats():
    assert parse_amount("28.000") == 28000
    assert parse_amount("28,000") == 28000
    assert parse_amount("Rp 39.600") == 39600
    assert parse_amount("2.00") == 2
    assert parse_amount("28.000,00") == 28000
    assert parse_amount("@12.000") == 12000
    assert parse_amount("-9,545") == -9545
    assert parse_amount("Less Ice") is None
    assert parse_amount(None) is None
    assert amount_key("-7,800", "discount") == 7800


def test_gold_from_parse_handles_single_item_and_lists():
    g = gold_from_parse({"menu": {"nm": "TEA", "price": "8.000"},
                         "total": {"total_price": "8.000", "cashprice": ["5.000", "3.000"]}})
    assert g["items"] == [{"name": "TEA", "count": None, "price": "8.000"}]
    assert g["cash"] == ["5.000", "3.000"] and g["subtotal"] is None


def test_rules_pass_and_fail():
    ok = {"subtotal": "28.182", "tax": "2.818", "total": "31.000", "cash": "50.000", "change": "19.000",
          "items": [{"price": "28.182"}]}
    assert all(r["ok"] for r in check(ok))
    bad = dict(ok, change="19.500")
    st = field_status(bad, ["change", "cash", "total", "subtotal", "items", "card"])
    assert st["change"] == "failed" and st["cash"] == "failed" and st["total"] == "failed"
    assert st["subtotal"] == "passed" and st["items"] == "passed" and st["card"] == "unchecked"


def test_format_rule_flags_text_in_amount():
    st = field_status({"discount": "70% Less Ice", "total": "Rp 28.000"}, ["discount", "total"])
    assert st["discount"] == "failed" and st["total"] == "unchecked"
    assert any(r["rule"] == "format" and not r["ok"] for r in check({"discount": "Less Ice"}))


def test_unit_correct_and_agreement():
    gold = {"total": "45,500", "subtotal": None, "cash": ["5.000", "3.000"], "items": [{"price": "16,500"}]}
    assert unit_correct("total", gold, {"total": "45.500"}) is True
    assert unit_correct("subtotal", gold, {"subtotal": None}) is None
    assert unit_correct("subtotal", gold, {"subtotal": "45,500"}) is False
    assert unit_correct("cash", gold, {"cash": "3.000"}) is True
    assert unit_correct("items", gold, {"items": [{"price": "@16,500"}]}) is True
    assert units_agree("total", {"total": "45,500"}, {"total": "45.500"})


def test_policies():
    rows = [
        {"correct": True, "status": "passed", "agree": True},
        {"correct": False, "status": "failed", "agree": True},
        {"correct": False, "status": "unchecked", "agree": False},
        {"correct": True, "status": "unchecked", "agree": True},
    ]
    s = policy_summary(rows, "rules_and_agreement")
    assert s["accepted"] == 2 and s["errors_let_through"] == 0 and s["errors_caught_share"] == 1.0
    assert policy_summary(rows, "accept_all")["accepted_accuracy"] == 0.5
    assert not accept("confirmed_and_agreement", "unchecked", True)


def test_parse_output_variants():
    p, ok = parse_output('```json\n{"total":"8,000","items":[{"name":"A","price":"8,000"}]}\n```')
    assert ok and p["total"] == "8,000" and p["items"][0]["price"] == "8,000"
    p, ok = parse_output('[{"name":"A","count":"1","price":"8.000"}]{"total":"8.000","cash":null}')
    assert ok and p["items"][0]["name"] == "A" and p["total"] == "8.000"
    p, ok = parse_output("no json here")
    assert not ok and p["total"] is None
    p, ok = parse_output('{"total": 8000, "items": [{"name": "A", "price": 8000}]}')
    assert ok and p["total"] == "8000"


def test_ocr_lines_and_extract():
    words = [("TOTAL", 1.0, [0.2, 0.40, 0.1, 0.02]), ("45,500", 1.0, [0.6, 0.401, 0.1, 0.02]),
             ("1 TEA", 1.0, [0.2, 0.50, 0.1, 0.02]), ("45,500", 1.0, [0.6, 0.50, 0.1, 0.02]),
             ("PB1:", 1.0, [0.2, 0.30, 0.1, 0.02])]
    lines = group_lines(words)
    assert lines == ["1 TEA 45,500", "TOTAL 45,500", "PB1:"]
    rec = extract(lines)
    assert rec["total"] == "45,500" and rec["tax"] is None
    assert rec["items"] == [{"name": "TEA", "count": "1", "price": "45,500"}]
