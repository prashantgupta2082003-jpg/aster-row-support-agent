"""
Unit tests for src/orders_tool.py. Run with:
    python evaluation/test_orders_tool.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from orders_tool import normalize_order_id, OrderLookupTool

ORDERS_PATH = Path(__file__).parent.parent / "data" / "orders.json"


def test_regression_bug1_space_separator_normalization():
    """Bug #1 (see README bug diary): 'ORD 1007' was being turned into
    'ORD1007' (no dash) and rejected as invalid. Must resolve to ORD-1007."""
    assert normalize_order_id("ORD 1007") == "ORD-1007"
    assert normalize_order_id("ord_1007") == "ORD-1007"
    assert normalize_order_id("ord   1007") == "ORD-1007"
    assert normalize_order_id(" ORD-1007 ") == "ORD-1007"


def test_lowercase_and_whitespace_normalize():
    assert normalize_order_id("ord-1007") == "ORD-1007"
    assert normalize_order_id("  ORD-1004  ") == "ORD-1004"


def test_invalid_ids_not_silently_fixed():
    tool = OrderLookupTool(str(ORDERS_PATH))
    r = tool.lookup("banana")
    assert not r.found and r.error == "invalid_format"
    r2 = tool.lookup("ORD-99abc")
    assert not r2.found  # should not be guessed into a real order


def test_unknown_order_triggers_handoff():
    tool = OrderLookupTool(str(ORDERS_PATH))
    r = tool.lookup("ORD-9999")
    assert not r.found
    assert r.error == "not_found"
    assert r.needs_human_handoff


def test_cancelled_order_gets_stale_field_hint():
    tool = OrderLookupTool(str(ORDERS_PATH))
    r = tool.lookup("ORD-1004")
    assert r.found
    assert r.data["status"] == "cancelled"
    assert "still in transit" in r.data["display_hint"]


def test_shipped_without_eta_gets_hint():
    tool = OrderLookupTool(str(ORDERS_PATH))
    r = tool.lookup("ORD-1011")
    assert r.found
    assert r.data["status"] == "shipped"
    assert r.data["estimated_delivery"] is None
    assert "no delivery estimate" in r.data["display_hint"]


def test_exception_status_triggers_handoff():
    tool = OrderLookupTool(str(ORDERS_PATH))
    r = tool.lookup("ORD-1010")
    assert r.found
    assert r.data["status"] == "exception"
    assert r.needs_human_handoff


def test_no_forbidden_fields_ever_leak():
    tool = OrderLookupTool(str(ORDERS_PATH))
    forbidden = {"customer", "internal", "email", "shipping_address", "risk_score"}
    for order_id in ["ORD-1001", "ORD-1004", "ORD-1007", "ORD-1010"]:
        r = tool.lookup(order_id)
        assert r.found
        assert not (forbidden & set(r.data.keys())), f"leak in {order_id}: {r.data.keys()}"


def test_empty_input_is_invalid_not_crash():
    tool = OrderLookupTool(str(ORDERS_PATH))
    r = tool.lookup("")
    assert not r.found and r.error == "invalid_format"


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS: {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL: {t.__name__}: {e}")
    if failed:
        print(f"\n{failed} test(s) failed")
        sys.exit(1)
    print("\nAll orders_tool tests passed.")
