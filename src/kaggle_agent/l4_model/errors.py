"""Typed errors, Result wrapper, and canonical CLI exit codes."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, Generic, Mapping, Optional, TypeVar, Union

T = TypeVar("T")
E = TypeVar("E")


class ExitCode(IntEnum):
    """Canonical exit codes aligned with TokenGuard."""

    OK = 0
    ERROR = 1
    BUDGET_REJECTED = 2


@dataclass(frozen=True)
class DomainError:
    """Explicit structured domain error."""

    code: str
    message: str
    retryable: bool = False
    details: Mapping[str, Union[str, int, float, bool]] = field(default_factory=dict)


@dataclass(frozen=True)
class Ok(Generic[T]):
    """Successful result wrapper."""

    value: T
    ok: bool = True


@dataclass(frozen=True)
class Err(Generic[E]):
    """Failed result wrapper."""

    error: E
    ok: bool = False


Result = Union[Ok[T], Err[E]]
