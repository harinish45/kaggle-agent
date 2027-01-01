"""Fail-safe offline TokenizerAdapter with script/class-weighted estimator + optional tiktoken."""

from __future__ import annotations

import math
from typing import Callable, Optional, Protocol


class TokenizerAdapter(Protocol):
    """Port for offline token counting."""

    def count(self, text: str) -> int:
        """Return estimated token count for text."""


class ConservativeEstimator:
    """Script- and character-class-weighted offline estimator (handles digits, code, CJK, emoji).

    When `tiktoken` is not installed, weights digits/punctuation/CJK/emoji higher than Latin text
    to avoid the severe under-counting of flat byte/char division on numeric tables & encoded blobs.
    """

    def __init__(self, chars_per_token: float = 3.2) -> None:
        if chars_per_token <= 0.0:
            raise ValueError("chars_per_token must be positive")
        self._chars_per_token = chars_per_token

    def count(self, text: str) -> int:
        if not text:
            return 0
        # Accumulate fractional tokens by character class.
        tokens = 0.0
        for ch in text:
            code = ord(ch)
            if code >= 0x1F000:  # emoji / supplemental symbols
                tokens += 1.5
            elif code >= 0x2E80:  # CJK / Hangul / kana / fullwidth
                tokens += 1.15
            elif code >= 0x80:  # other non-ASCII Unicode
                tokens += 0.70
            elif "0" <= ch <= "9":  # digits tokenize poorly (~0.5 tok/char in BPE)
                tokens += 0.50
            elif ch.isalpha():  # Latin letters (~0.27 tok/char)
                tokens += 0.27
            elif ch.isspace():
                tokens += 0.12
            else:  # punctuation / symbols / operators
                tokens += 0.55
        # Guard against short base64/hex runs and match baseline chars_per_token floor slightly conservatively.
        return max(1, int(math.ceil(tokens)))


def _try_load_tiktoken(encoding_name: str = "o200k_base") -> Optional[TokenizerAdapter]:
    try:
        import tiktoken  # type: ignore[import-not-found]

        enc = tiktoken.get_encoding(encoding_name)

        class _TiktokenAdapter:
            def count(self, text: str) -> int:
                return len(enc.encode(text)) if text else 0

        return _TiktokenAdapter()
    except Exception:
        return None


class ResilientTokenizer:
    """Wraps a primary TokenizerAdapter (tiktoken if present) and falls back safely on any error."""

    def __init__(
        self,
        primary: TokenizerAdapter | None = None,
        fallback: ConservativeEstimator | None = None,
        on_fallback: Callable[[str], None] | None = None,
        chars_per_token: float = 3.2,
        use_tiktoken: bool = False,
    ) -> None:
        self._fallback = fallback or ConservativeEstimator(chars_per_token=chars_per_token)
        # Opt-in only (fixes N5: never silently download BPE vocab on default offline guard path).
        tik = _try_load_tiktoken() if use_tiktoken else None
        self._primary = primary or tik or self._fallback
        self._on_fallback = on_fallback
        self.fallback_count = 0
        self.using_exact_tokenizer = primary is not None or (self._primary is not self._fallback)

    def count(self, text: str) -> int:
        if self._primary is self._fallback:
            return self._fallback.count(text)
        try:
            result = self._primary.count(text)
            if not isinstance(result, int) or result < 0:
                raise ValueError("Tokenizer returned invalid negative or non-int count")
            return result
        except Exception as exc:
            self.fallback_count += 1
            if self._on_fallback is not None:
                self._on_fallback(type(exc).__name__)
            return self._fallback.count(text)
