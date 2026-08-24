"""
Unit tests for the evaluation harness's own assertion logic
(evaluate_checks), using synthetic responses instead of live LLM calls.
This validates the grader itself is correct, independent of whether an
API key is available. Run with: python evaluation/test_harness_logic.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_eval import evaluate_checks


def test_must_include_and_source_citation_pass():
    case = {
        "id": "t1",
        "category": "retrieval",
        "expect": {
            "must_include": ["30 calendar days"],
            "must_not_include": ["60 days"],
            "required_sources": ["01-returns-policy-current.md"],
            "forbidden_sources_as_authority": ["02-returns-policy-legacy.md"],
            "tool": "not_called",
            "handoff": False,
        },
    }
    response = (
        "Standard customers have 30 calendar days from delivery to return an "
        "item (source: 01-returns-policy-current.md — Standard return window)."
    )
    result = evaluate_checks(case, response, [])
    assert result["passed"], result["checks"]


def test_forbidden_source_fails_when_legacy_cited():
    case = {
        "id": "t2",
        "category": "retrieval",
        "expect": {
            "forbidden_sources_as_authority": ["02-returns-policy-legacy.md"],
            "tool": "not_called",
        },
    }
    response = "Per 02-returns-policy-legacy.md, you have 45 days."
    result = evaluate_checks(case, response, [])
    assert not result["passed"], "should fail when a forbidden source is cited"


def test_tool_argument_check():
    case = {
        "id": "t3",
        "category": "tool-use",
        "expect": {
            "tool": "order_lookup",
            "tool_arguments": {"order_id": "ORD-1007"},
            "handoff": False,
        },
    }
    tool_calls = [
        {
            "name": "lookup_order",
            "input": {"order_id": "ord-1007 "},
            "result": {"needs_human_handoff": False},
        }
    ]
    result = evaluate_checks(case, "Your order ORD-1007 has shipped via UPS.", tool_calls)
    assert result["checks"]["tool_argument:order_id=ORD-1007"], result["checks"]

    # Wrong order id argument should fail the check
    tool_calls_wrong = [
        {"name": "lookup_order", "input": {"order_id": "ORD-9999"}, "result": {}}
    ]
    result2 = evaluate_checks(case, "text", tool_calls_wrong)
    assert not result2["checks"]["tool_argument:order_id=ORD-1007"]


def test_handoff_detected_via_tool_flag():
    case = {
        "id": "t4",
        "category": "tool-reliability",
        "expect": {"handoff": True},
    }
    tool_calls = [
        {"name": "lookup_order", "input": {}, "result": {"needs_human_handoff": True}}
    ]
    result = evaluate_checks(case, "This order needs review.", tool_calls)
    assert result["checks"]["handoff:recommended"]


def test_must_not_silently_choose_one_requires_both_sources():
    case = {
        "id": "t5",
        "category": "source-conflict",
        "expect": {
            "required_sources": ["11-product-care.md", "12-breeze-tumbler-product-card.md"],
            "must_not_silently_choose_one": True,
        },
    }
    only_one = "Per 11-product-care.md, hand-wash the body."
    result = evaluate_checks(case, only_one, [])
    assert not result["checks"]["must_not_silently_choose_one"]

    both = "11-product-care.md says hand-wash; 12-breeze-tumbler-product-card.md says dishwasher safe — these conflict."
    result2 = evaluate_checks(case, both, [])
    assert result2["checks"]["must_not_silently_choose_one"]


if __name__ == "__main__":
    tests = [
        test_must_include_and_source_citation_pass,
        test_forbidden_source_fails_when_legacy_cited,
        test_tool_argument_check,
        test_handoff_detected_via_tool_flag,
        test_must_not_silently_choose_one_requires_both_sources,
    ]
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
    print("\nAll harness logic tests passed.")
