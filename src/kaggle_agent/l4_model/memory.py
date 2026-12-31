"""Immutable self-improvement memory models: Episodes, Lessons, StrategyStats."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Outcome(str, Enum):
    """Execution outcome for an ML iteration episode."""

    SUCCEEDED = "SUCCEEDED"
    IMPROVED = "IMPROVED"
    REGRESSED = "REGRESSED"
    FAILED = "FAILED"


class MetricDirection(str, Enum):
    """Optimization direction of a competition metric."""

    MAXIMIZE = "MAXIMIZE"
    MINIMIZE = "MINIMIZE"


class ErrorCategory(str, Enum):
    """Structured error taxonomy for reflection and lesson extraction."""

    NONE = "NONE"
    MEMORY = "MEMORY"
    SHAPE = "SHAPE"
    LEAKAGE = "LEAKAGE"
    MISSING_COLUMN = "MISSING_COLUMN"
    DTYPE = "DTYPE"
    TIMEOUT = "TIMEOUT"
    IMPORT = "IMPORT"
    SYNTAX = "SYNTAX"
    HYPERPARAM = "HYPERPARAM"
    OTHER = "OTHER"


class StrategyStatus(str, Enum):
    """Lifecycle status of an evolving strategy."""

    CANDIDATE = "CANDIDATE"
    PROMOTED = "PROMOTED"
    DEMOTED = "DEMOTED"


@dataclass(frozen=True)
class Episode:
    """Single executed Kaggle ML iteration captured for self-improvement."""

    episode_id: str
    competition: str
    task_type: str
    strategy_name: str
    task_description: str
    code_summary: str
    code_hash: str
    metric_name: str
    metric_direction: MetricDirection
    metric_before: Optional[float]
    metric_after: Optional[float]
    tokens_used: int
    iterations_to_pass: int
    outcome: Outcome
    error_category: ErrorCategory
    error_message: str
    created_at: str

    def metric_gain(self) -> float:
        """Signed gain where positive ALWAYS means improvement."""
        if self.metric_before is None or self.metric_after is None:
            return 0.0
        raw_delta = self.metric_after - self.metric_before
        return raw_delta if self.metric_direction == MetricDirection.MAXIMIZE else -raw_delta


@dataclass(frozen=True)
class Lesson:
    """Actionable heuristic learned from episode outcomes."""

    lesson_id: str
    scope: str
    task_type: str
    error_category: ErrorCategory
    strategy_name: str
    rule_text: str
    confidence: float
    evidence_count: int
    positive_count: int
    negative_count: int
    status: StrategyStatus
    updated_at: str


@dataclass(frozen=True)
class StrategyStats:
    """Rolling EMA efficiency stats per (task_type, strategy_name)."""

    task_type: str
    strategy_name: str
    runs: int
    successes: int
    improvements: int
    failures: int
    ema_efficiency: float
    avg_tokens: float
    avg_iterations: float
    status: StrategyStatus
    updated_at: str

    def success_rate(self) -> float:
        """Return success+improvement fraction in [0.0, 1.0]."""
        if self.runs <= 0:
            return 0.0
        return (self.successes + self.improvements) / self.runs
