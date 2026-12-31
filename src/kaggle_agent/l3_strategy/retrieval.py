"""Offline BM25-like lexical retriever with multiplicative boost gating (fixes B14)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, List, Sequence, TypeVar

T = TypeVar("T")

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize_text(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer suitable for ML task descriptions."""
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) > 1]


def rank_bm25(
    query: str,
    items: Sequence[T],
    text_fn: Callable[[T], str],
    limit: int = 4,
    boost_fn: Callable[[T], float] | None = None,
) -> List[T]:
    """Rank items offline using BM25; zero-match items can NEVER outrank lexical matches."""
    if not items or limit <= 0:
        return []

    query_tokens = tokenize_text(query)
    if not query_tokens:
        ordered = sorted(
            items,
            key=lambda x: boost_fn(x) if boost_fn else 0.0,
            reverse=True,
        )
        return list(ordered[:limit])

    doc_tokens = [tokenize_text(text_fn(item)) for item in items]
    doc_freqs: Counter[str] = Counter()
    for toks in doc_tokens:
        for tok in set(toks):
            doc_freqs[tok] += 1

    n_docs = len(items)
    avgdl = max(sum(len(t) for t in doc_tokens) / max(n_docs, 1), 1.0)
    k1 = 1.5
    b = 0.75

    scored: List[tuple[int, float, int, T]] = []
    for idx, (item, toks) in enumerate(zip(items, doc_tokens)):
        tf = Counter(toks)
        dl = len(toks)
        bm25_score = 0.0
        for qtok in query_tokens:
            f = tf.get(qtok, 0)
            if f == 0:
                continue
            df = doc_freqs.get(qtok, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = f + k1 * (1.0 - b + b * (dl / avgdl))
            bm25_score += idf * ((f * (k1 + 1.0)) / denom)
        has_match = 1 if bm25_score > 0.0 else 0
        boost = boost_fn(item) if boost_fn is not None else 0.0
        # Multiplicative boost on matched docs only; non-matches always sort after matches.
        final_score = bm25_score * (1.0 + max(-0.5, min(2.0, boost))) if has_match else boost
        scored.append((has_match, final_score, -idx, item))

    scored.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    return [item for _, _, _, item in scored[:limit]]
