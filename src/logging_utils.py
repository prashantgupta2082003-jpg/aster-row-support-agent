"""
Plain structured JSON-lines logging for observability.

Never logs secrets (no API keys are ever passed into logged payloads —
only queries, retrieved chunk text/metadata, tool inputs/outputs, and
final responses, all of which are already customer-facing or derived
from the public knowledge base).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class TraceLogger:
    def __init__(self, path: str):
        self.path = Path(path)

    def _write(self, record: dict[str, Any]) -> None:
        record["ts"] = time.time()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def log_user_message(self, session_id: str, message: str, history: list) -> None:
        self._write(
            {
                "event": "user_message",
                "session_id": session_id,
                "message": message,
                "history_length": len(history),
            }
        )

    def log_retrieval(self, query: str, payload: dict[str, Any]) -> None:
        self._write(
            {
                "event": "retrieval",
                "query": query,
                "num_results": len(payload.get("results", [])),
                "top_sources": [r["filename"] for r in payload.get("results", [])[:3]],
                "conflict_detected": payload.get("conflict_detected"),
            }
        )

    def log_tool_call(self, tool_name: str, tool_input: dict, result: dict) -> None:
        self._write(
            {
                "event": "tool_call",
                "tool": tool_name,
                "input": tool_input,
                "sanitized_result": result,
            }
        )

    def log_final_response(self, session_id: str, text: str, tool_calls: list) -> None:
        self._write(
            {
                "event": "final_response",
                "session_id": session_id,
                "response": text,
                "num_tool_calls": len(tool_calls),
                "tools_used": [t["name"] for t in tool_calls],
            }
        )

    def log_error(self, context: str, error: str) -> None:
        self._write({"event": "error", "context": context, "error": error})
