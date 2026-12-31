"""Explicit Finite State Machine for Kaggle ML workflow stages."""

from __future__ import annotations

from enum import Enum
from typing import Dict, FrozenSet


class WorkflowState(str, Enum):
    """Deterministic workflow states reverse-engineered and hardened from MSNP1381/kaggle-Agent."""

    SCRAPE = "SCRAPE"
    PROFILE = "PROFILE"
    PLAN = "PLAN"
    ENHANCE = "ENHANCE"
    CODE = "CODE"
    EXECUTE = "EXECUTE"
    REFLECT = "REFLECT"
    REPLAN = "REPLAN"
    SUBMIT = "SUBMIT"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


ALLOWED_TRANSITIONS: Dict[WorkflowState, FrozenSet[WorkflowState]] = {
    WorkflowState.SCRAPE: frozenset({WorkflowState.PROFILE, WorkflowState.FAILED, WorkflowState.CANCELLED}),
    WorkflowState.PROFILE: frozenset({WorkflowState.PLAN, WorkflowState.FAILED, WorkflowState.CANCELLED}),
    WorkflowState.PLAN: frozenset({WorkflowState.ENHANCE, WorkflowState.SUCCEEDED, WorkflowState.FAILED, WorkflowState.CANCELLED}),
    WorkflowState.ENHANCE: frozenset({WorkflowState.CODE, WorkflowState.REPLAN, WorkflowState.FAILED, WorkflowState.CANCELLED}),
    WorkflowState.CODE: frozenset({WorkflowState.EXECUTE, WorkflowState.REFLECT, WorkflowState.FAILED, WorkflowState.CANCELLED}),
    WorkflowState.EXECUTE: frozenset({WorkflowState.REFLECT, WorkflowState.ENHANCE, WorkflowState.REPLAN, WorkflowState.SUBMIT, WorkflowState.FAILED, WorkflowState.CANCELLED}),
    WorkflowState.REFLECT: frozenset({WorkflowState.CODE, WorkflowState.ENHANCE, WorkflowState.REPLAN, WorkflowState.SUBMIT, WorkflowState.FAILED, WorkflowState.CANCELLED}),
    WorkflowState.REPLAN: frozenset({WorkflowState.ENHANCE, WorkflowState.SUBMIT, WorkflowState.FAILED, WorkflowState.CANCELLED}),
    WorkflowState.SUBMIT: frozenset({WorkflowState.SUCCEEDED, WorkflowState.REFLECT, WorkflowState.FAILED, WorkflowState.CANCELLED}),
    WorkflowState.SUCCEEDED: frozenset(),
    WorkflowState.FAILED: frozenset(),
    WorkflowState.CANCELLED: frozenset(),
}


def can_transition(source: WorkflowState, target: WorkflowState) -> bool:
    """Return True if transitioning from source to target is permitted."""
    return target in ALLOWED_TRANSITIONS[source]


def assert_transition(source: WorkflowState, target: WorkflowState) -> None:
    """Raise ValueError if a workflow state transition is illegal."""
    if not can_transition(source, target):
        raise ValueError(f"Illegal workflow transition: {source.value} -> {target.value}")
