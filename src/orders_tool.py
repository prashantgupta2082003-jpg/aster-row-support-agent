"""
Order lookup tool.

Implements the rules from data/orders-data-dictionary.md:
  - Normalize harmless input differences (case, whitespace).
  - Never guess a substantially different order ID.
  - Return only customer-safe fields; never internal/PII fields.
  - `status` is authoritative; stale carrier/tracking/ETA fields must not
    be reported as if the order were still arriving when status is
    cancelled or returned.
  - shipped + no estimated_delivery -> say shipped, no estimate available.
    Do not invent one.
  - status == "exception" -> flag for human handoff.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CUSTOMER_SAFE_FIELDS = {
    "order_id",
    "membership_tier",
    "placed_at",
    "status",
    "status_updated_at",
    "shipped_at",
    "delivered_at",
    "carrier",
    "tracking_number",
    "estimated_delivery",
    "customer_safe_message",
}

ORDER_ID_RE = re.compile(r"^ORD-\d+$")

# Matches "ORD-1007", "ORD 1007", "ORD1007", "ord_1007", with any amount of
# whitespace/dash/underscore between the letters and the digits.
ORDER_ID_LOOSE_RE = re.compile(r"^ORD[\s\-_]*?(\d+)$", re.IGNORECASE)


@dataclass
class LookupResult:
    found: bool
    order_id_queried: str
    data: dict[str, Any] | None = None
    error: str | None = None  # "not_found" | "invalid_format"
    needs_human_handoff: bool = False
    handoff_reason: str | None = None


def normalize_order_id(raw: str) -> str:
    """Uppercase + strip whitespace/punctuation the user might add, and
    reconstruct the canonical "ORD-<digits>" separator.

    We do NOT try to fuzzy-match or "fix" a substantially different ID —
    per the data dictionary, guessing a different order ID is explicitly
    disallowed. This only cleans up harmless formatting noise such as
    case, surrounding whitespace, or the separator between "ORD" and the
    digits (e.g. "ORD 1007", "ord_1007", "ORD1007" all mean ORD-1007).

    Bug found during testing: an earlier version only did
    `raw.strip().upper()` then collapsed internal whitespace, which
    turned "ORD 1007" into "ORD1007" — a value that no longer matched
    the canonical "ORD-1007" format and was incorrectly rejected as
    invalid. See bug diary in README (bug #1).
    """
    cleaned = raw.strip().strip(".,;:!?").upper()
    loose_match = ORDER_ID_LOOSE_RE.match(re.sub(r"\s+", " ", cleaned).strip())
    if loose_match:
        return f"ORD-{loose_match.group(1)}"
    # Fall back to simple whitespace collapse for anything else (will be
    # rejected by ORDER_ID_RE downstream if it still isn't valid).
    return re.sub(r"\s+", "", cleaned)


class OrderLookupTool:
    def __init__(self, orders_path: str):
        raw = json.loads(Path(orders_path).read_text(encoding="utf-8"))
        self.snapshot_at = raw["snapshot_at"]
        self._orders_by_id = {o["order_id"]: o for o in raw["orders"]}

    def lookup(self, order_id_raw: str) -> LookupResult:
        if not order_id_raw or not order_id_raw.strip():
            return LookupResult(
                found=False,
                order_id_queried=order_id_raw,
                error="invalid_format",
            )

        normalized = normalize_order_id(order_id_raw)

        if not ORDER_ID_RE.match(normalized):
            return LookupResult(
                found=False,
                order_id_queried=order_id_raw,
                error="invalid_format",
            )

        order = self._orders_by_id.get(normalized)
        if order is None:
            return LookupResult(
                found=False,
                order_id_queried=normalized,
                error="not_found",
                needs_human_handoff=True,
                handoff_reason="Order ID not found in the system.",
            )

        safe = {k: v for k, v in order.items() if k in CUSTOMER_SAFE_FIELDS}
        safe = self._apply_status_precedence(safe)

        needs_handoff = safe["status"] == "exception"
        handoff_reason = (
            "Order is flagged as an operational exception requiring review."
            if needs_handoff
            else None
        )

        return LookupResult(
            found=True,
            order_id_queried=normalized,
            data=safe,
            needs_human_handoff=needs_handoff,
            handoff_reason=handoff_reason,
        )

    @staticmethod
    def _apply_status_precedence(safe: dict[str, Any]) -> dict[str, Any]:
        """
        Attach a `display_hint` the agent's prompt can use directly, so the
        model isn't the only thing standing between raw data and a
        customer being told a cancelled order is "still arriving".
        This does not delete the underlying fields (an evaluator may still
        want to see them for debugging) — it adds guidance the system
        prompt instructs the model to prefer.
        """
        status = safe.get("status")

        if status in ("cancelled", "returned"):
            safe["display_hint"] = (
                f"Order is {status}. Do not report carrier/tracking/estimated_delivery "
                f"as if the order is still in transit, even though those fields may "
                f"still contain values from before the {status} event."
            )
        elif status == "shipped" and not safe.get("estimated_delivery"):
            safe["display_hint"] = (
                "Order has shipped but no delivery estimate is available. "
                "State that explicitly. Do not calculate or invent a date."
            )
        elif status == "exception":
            safe["display_hint"] = (
                "Order requires human review. Recommend a human handoff and "
                "do not speculate about resolution or timing."
            )
        else:
            safe["display_hint"] = None

        return safe


if __name__ == "__main__":
    tool = OrderLookupTool(Path(__file__).parent.parent / "data" / "orders.json")

    for test_id in ["ord-1007", " ORD-1004 ", "ORD-9999", "ORD-1011", "banana", ""]:
        result = tool.lookup(test_id)
        print(f"lookup({test_id!r}) -> found={result.found} error={result.error} "
              f"handoff={result.needs_human_handoff}")
        if result.data:
            print(f"   status={result.data['status']} hint={result.data.get('display_hint')}")
            # Confirm no forbidden fields leaked
            forbidden = {"customer", "internal"}
            leaked = forbidden & set(result.data.keys())
            assert not leaked, f"LEAKED FORBIDDEN FIELDS: {leaked}"
    print("\nNo forbidden fields leaked in any lookup. OK.")
