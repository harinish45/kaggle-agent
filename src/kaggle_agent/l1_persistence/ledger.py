"""Rolling-window SessionLedger partitioned by (tenant_id, session_id) with bounded LRU."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class SessionSnapshot:
    """Immutable view of a session's cumulative token usage."""

    tenant_id: str
    session_id: str
    used_tokens: int
    limit_tokens: int

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.limit_tokens - self.used_tokens)

    @property
    def utilization_ratio(self) -> float:
        if self.limit_tokens <= 0:
            return 1.0
        return round(min(1.0, self.used_tokens / self.limit_tokens), 4)


class SessionLedger:
    """Bounded in-memory rolling session token ledger preventing cross-turn drift."""

    def __init__(self, default_limit: int, max_sessions: int = 1024) -> None:
        if default_limit <= 0:
            raise ValueError("default_limit must be positive")
        if max_sessions <= 0:
            raise ValueError("max_sessions must be positive")
        self._default_limit = default_limit
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[Tuple[str, str], int] = OrderedDict()

    def _key(self, tenant_id: str, session_id: str) -> Tuple[str, str]:
        return (tenant_id or "default", session_id or "default")

    def snapshot(self, tenant_id: str, session_id: str) -> SessionSnapshot:
        key = self._key(tenant_id, session_id)
        used = self._sessions.get(key, 0)
        if key in self._sessions:
            self._sessions.move_to_end(key)
        return SessionSnapshot(
            tenant_id=key[0],
            session_id=key[1],
            used_tokens=used,
            limit_tokens=self._default_limit,
        )

    def record(self, tenant_id: str, session_id: str, tokens: int) -> SessionSnapshot:
        if tokens < 0:
            raise ValueError("tokens cannot be negative")
        key = self._key(tenant_id, session_id)
        current = self._sessions.get(key, 0)
        self._sessions[key] = current + tokens
        self._sessions.move_to_end(key)
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)
        return self.snapshot(tenant_id, session_id)
