"""Immutable context message and TokenGuard compaction manifest models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Tuple


class Priority(str, Enum):
    """Message retention priority ordered from highest to lowest."""

    PINNED = "PINNED"
    HIGH = "HIGH"
    NORMAL = "NORMAL"
    LOW = "LOW"
    TOOL_OUTPUT = "TOOL_OUTPUT"


class GuardDecision(str, Enum):
    """TokenGuard pre-flight decision."""

    ALLOW = "ALLOW"
    SHRINK = "SHRINK"
    REJECT = "REJECT"


@dataclass(frozen=True)
class ContextMessage:
    """Immutable message passed through the TokenGuard compaction ladder."""

    id: str
    role: str
    content: str
    priority: Priority = Priority.NORMAL
    turn_index: int = 0
    pinned: bool = False

    def effective_priority(self) -> Priority:
        """Pinned messages are always treated as PINNED regardless of nominal tag."""
        return Priority.PINNED if self.pinned else self.priority


@dataclass(frozen=True)
class CompactionManifest:
    """Explicit audit trail emitted on every TokenGuard decision — never silent."""

    kept_ids: Tuple[str, ...] = field(default_factory=tuple)
    dropped_ids: Tuple[str, ...] = field(default_factory=tuple)
    summarized_ids: Tuple[str, ...] = field(default_factory=tuple)
    tokens_before: int = 0
    tokens_after: int = 0
    strategies_used: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        """Serialize manifest to a JSON-safe dictionary."""
        return {
            "kept": list(self.kept_ids),
            "dropped": list(self.dropped_ids),
            "summarized": list(self.summarized_ids),
            "tokensBefore": self.tokens_before,
            "tokensAfter": self.tokens_after,
            "tokensSaved": max(0, self.tokens_before - self.tokens_after),
            "strategiesUsed": list(self.strategies_used),
        }
