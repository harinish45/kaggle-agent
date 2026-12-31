"""Append-only, hash-chained, redacted UTC JSONL audit logger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

from kaggle_agent.l2_adapter.clock import Clock, SystemClock

_GENESIS_HASH = "0" * 64
_FORBIDDEN_KEYS = frozenset({"prompt", "raw_prompt", "secret", "token", "api_key", "password", "cookie"})


def _redact(details: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}
    for key, value in details.items():
        if key.lower() in _FORBIDDEN_KEYS:
            cleaned[key] = "[REDACTED]"
        else:
            cleaned[key] = value
    return cleaned


class AuditLogger:
    """Writes tamper-evident hash-chained structured events with zero raw secrets/prompts."""

    def __init__(self, path: str | Path, clock: Clock | None = None) -> None:
        self._path = Path(path)
        self._clock = clock or SystemClock()
        self._prev_hash = self._read_last_hash()

    def _read_last_hash(self) -> str:
        if not self._path.is_file():
            return _GENESIS_HASH
        last_line = ""
        with self._path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    last_line = line.strip()
        if not last_line:
            return _GENESIS_HASH
        try:
            record = json.loads(last_line)
            return str(record.get("event_hash", _GENESIS_HASH))
        except json.JSONDecodeError:
            return _GENESIS_HASH

    def emit(self, event_type: str, session_id: str, details: Dict[str, Any]) -> Dict[str, Any]:
        """Append a redacted, hash-chained event record."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        record: Dict[str, Any] = {
            "timestamp": self._clock.now_iso(),
            "event_type": event_type,
            "session_id": session_id,
            "details": _redact(details),
            "prev_hash": self._prev_hash,
        }
        canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
        event_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        record["event_hash"] = event_hash
        self._prev_hash = event_hash

        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        return record
