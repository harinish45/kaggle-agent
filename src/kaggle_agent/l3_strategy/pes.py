"""Pure PES evolutionary selection primitives lifted from baidu-baige/LoongFlow (Apache-2.0).

Source concepts adapted into zero-dependency stdlib:
- agentsdk/memory/evolution/boltzmann.py:
  - structural population diversity metric (0.4*len + 0.3*line + 0.3*char)
  - adaptive diversity-driven temperature control with smoothing blend
  - numerically stable Boltzmann probability distribution
"""

from __future__ import annotations

import math
from enum import Enum
from typing import List, Optional, Sequence


class PESPhase(str, Enum):
    """LoongFlow Plan-Execute-Summary cognitive loop phases."""

    PLAN = "PLAN"
    EXECUTE = "EXECUTE"
    SUMMARY = "SUMMARY"


def code_diversity(solutions: Sequence[str]) -> float:
    """Compute mean pairwise structural diversity in [0.0, 1.0] without numpy."""
    if len(solutions) <= 1:
        return 0.0
    total = 0.0
    pairs = 0
    for i in range(len(solutions)):
        s1 = solutions[i] or ""
        set1 = set(s1)
        lines1 = s1.count("\n")
        for j in range(i + 1, len(solutions)):
            s2 = solutions[j] or ""
            set2 = set(s2)
            lines2 = s2.count("\n")

            len_diff = abs(len(s1) - len(s2)) / max(1, max(len(s1), len(s2)))
            line_diff = abs(lines1 - lines2) / max(1, max(lines1, lines2))
            union_size = max(1, max(len(set1), len(set2)))
            char_diff = len(set1.symmetric_difference(set2)) / union_size
            total += 0.4 * len_diff + 0.3 * line_diff + 0.3 * char_diff
            pairs += 1
    return round(total / pairs, 6) if pairs else 0.0


def adaptive_temperature(
    current_temp: float,
    diversity: float,
    min_temp: float = 0.5,
    max_temp: float = 2.0,
    base_temp: float = 1.0,
) -> float:
    """Adapt selection temperature based on diversity (0.8 new + 0.2 current blend)."""
    clamped_div = max(0.0, min(1.0, diversity))
    adjustment = 1.0 + (2.0 * clamped_div - 1.0)
    new_temp = max(min_temp, min(max_temp, base_temp * adjustment))
    return round(0.8 * new_temp + 0.2 * current_temp, 6)


def boltzmann_probabilities(
    scores: Sequence[float],
    temperature: float = 1.0,
    sampling_weights: Optional[Sequence[float]] = None,
    weight_power: float = 1.0,
) -> List[float]:
    """Numerically stable Boltzmann softmax probabilities with optional weight scaling."""
    if not scores:
        return []
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if sampling_weights is not None and len(sampling_weights) != len(scores):
        raise ValueError("sampling_weights length must match scores length")

    max_score = max(scores)
    exps = [math.exp((s - max_score) / temperature) for s in scores]
    if sampling_weights is not None:
        exps = [
            e * (max(w, 0.0) ** weight_power)
            for e, w in zip(exps, sampling_weights)
        ]
    denom = sum(exps)
    if denom <= 0.0:
        uniform = 1.0 / len(scores)
        return [uniform for _ in scores]
    return [round(e / denom, 6) for e in exps]
