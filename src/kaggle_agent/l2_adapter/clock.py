"""Injectable Clock abstraction for deterministic testing."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Protocol


class Clock(Protocol):
    """Wall-clock port."""

    def now_iso(self) -> str:
        """Return current UTC timestamp in ISO-8601 format."""

    def now_ms(self) -> int:
        """Return current Unix epoch milliseconds."""


class SystemClock:
    """Production UTC system clock."""

    def now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    def now_ms(self) -> int:
        return int(datetime.now(timezone.utc).timestamp() * 1000)


class FixedClock:
    """Deterministic clock for tests and replays."""

    def __init__(self, iso_ts: str = "2026-01-01T00:00:00Z", epoch_ms: int = 1767225600000) -> None:
        self._iso_ts = iso_ts
        self._epoch_ms = epoch_ms

    def now_iso(self) -> str:
        return self._iso_ts

    def now_ms(self) -> int:
        return self._epoch_ms
