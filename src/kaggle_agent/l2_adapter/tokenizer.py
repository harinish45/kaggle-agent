"""Fail-safe offline TokenizerAdapter with conservative fallback estimator."""

from __future__ import annotations

import math
from typing import Callable, Protocol


class TokenizerAdapter(Protocol):
    """Port for offline token counting."""

    def count(self, text: str) -> int:
        """Return estimated token count for text."""


class ConservativeEstimator:
    """Offline worst-case character-to-token estimator (never fails, never uses network)."""

    def __init__(self, chars_per_token: float = 3.2) -> None:
        if chars_per_token <= 0.0:
            raise ValueError("chars_per_token must be positive")
        self._chars_per_token = chars_per_token

    def count(self, text: str) -> int:
        if not text:
            return 0
        # Account for whitespace/punctuation density conservatively.
        byte_len = len(text.encode("utf-8"))
        return max(1, int(math.ceil(byte_len / self._chars_per_token)))


class ResilientTokenizer:
    """Wraps a primary TokenizerAdapter and falls back safely on any error."""

    def __init__(
        self,
        primary: TokenizerAdapter | None = None,
        fallback: ConservativeEstimator | None = None,
        on_fallback: Callable[[str], None] | None = None,
    ) -> None:
        self._fallback = fallback or ConservativeEstimator()
        self._primary = primary or self._fallback
        self._on_fallback = on_fallback
        self.fallback_count = 0

    def count(self, text: str) -> int:
        if self._primary is self._fallback:
            return self._fallback.count(text)
        try:
            result = self._primary.count(text)
            if not isinstance(result, int) or result < 0:
                raise ValueError("Tokenizer returned invalid negative or non-int count")
            return result
        except Exception as exc:  # Fail-safe adapter boundary: degrade to conservative estimator.
            self.fallback_count += 1
            if self._on_fallback is not None:
                self._on_fallback(type(exc).__name__)
            return self._fallback.count(text)
