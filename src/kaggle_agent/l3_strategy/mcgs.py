"""Pure MCGS search primitives lifted from InternScience/MLEvolve (Apache-2.0).

Source concepts adapted into zero-dependency stdlib:
- engine/search_node.py: UCT scoring & Bayesian Beta(alpha, beta) posterior mean
- engine/node_selection.py: piecewise exploration decay & branch-diverse Top-K
- engine/conditions.py: branch stagnation & cross-branch fusion triggers
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence


@dataclass(frozen=True)
class MCGSNode:
    """Immutable search-graph node for progressive Monte Carlo Graph Search."""

    node_id: str
    branch_id: int
    stage: str
    metric: Optional[float]
    visits: int = 0
    total_reward: float = 0.0
    alpha: int = 1
    beta: int = 1
    is_buggy: bool = False
    code_summary: str = ""

    def p_mean(self) -> float:
        """Bayesian Beta(alpha, beta) success probability estimate."""
        return self.alpha / (self.alpha + self.beta)

    def uct_value(self, parent_visits: int, exploration_constant: float = 1.414) -> float:
        """UCT = Q + c * sqrt(ln(N) / n); unvisited nodes return +inf."""
        if self.visits <= 0:
            return float("inf")
        n_parent = max(parent_visits, 1)
        exploitation = self.total_reward / self.visits
        exploration = exploration_constant * math.sqrt(math.log(n_parent) / self.visits)
        return exploitation + exploration


def piecewise_decay_c(
    step: int,
    initial_c: float = 1.414,
    t1: int = 20,
    t2: int = 60,
    alpha: float = 0.015,
    lower_bound: float = 0.7,
) -> float:
    """MLEvolve piecewise decay for exploration constant C."""
    if step < t1:
        return initial_c
    if step <= t2:
        return max(initial_c - alpha * (step - t1), lower_bound)
    return lower_bound


def select_top_k_diverse(
    nodes: Sequence[MCGSNode],
    k: int = 4,
    max_from_same_branch: int = 1,
    maximize: bool = True,
) -> List[MCGSNode]:
    """Select global Top-K valid nodes while enforcing branch diversity."""
    if k <= 0 or max_from_same_branch <= 0:
        return []
    valid = [n for n in nodes if not n.is_buggy and n.metric is not None]
    valid.sort(key=lambda n: float(n.metric), reverse=maximize)

    selected: List[MCGSNode] = []
    counts: Dict[int, int] = {}
    for node in valid:
        if len(selected) >= k:
            break
        used = counts.get(node.branch_id, 0)
        if used >= max_from_same_branch:
            continue
        selected.append(node)
        counts[node.branch_id] = used + 1
    return selected


def is_branch_stagnant(
    nodes: Sequence[MCGSNode],
    branch_id: int,
    threshold: int = 3,
    maximize: bool = True,
) -> bool:
    """Return True if recent attempts in a branch fail to beat the branch best."""
    branch_nodes = [
        n for n in nodes if n.branch_id == branch_id and not n.is_buggy and n.metric is not None
    ]
    if len(branch_nodes) < max(2, threshold):
        return False
    best_metric = (
        max(float(n.metric) for n in branch_nodes)
        if maximize
        else min(float(n.metric) for n in branch_nodes)
    )
    recent = branch_nodes[-threshold:]
    for node in recent:
        val = float(node.metric)
        if maximize and val >= best_metric:
            return False
        if not maximize and val <= best_metric:
            return False
    return True


def is_globally_stagnant(
    nodes: Sequence[MCGSNode],
    window_size: int = 5,
    improvement_threshold: float = 0.0,
    maximize: bool = True,
) -> bool:
    """Return True if no node in the last window improves beyond the prior best."""
    valid = [n for n in nodes if not n.is_buggy and n.metric is not None]
    if len(valid) <= window_size:
        return False
    prior = valid[:-window_size]
    recent = valid[-window_size:]
    best_prior = (
        max(float(n.metric) for n in prior)
        if maximize
        else min(float(n.metric) for n in prior)
    )
    for node in recent:
        val = float(node.metric)
        gain = (val - best_prior) if maximize else (best_prior - val)
        if gain > improvement_threshold:
            return False
    return True


def should_trigger_branch_fusion(
    nodes: Sequence[MCGSNode],
    *,
    elapsed_ratio: float,
    fusion_count: int = 0,
    max_fusions: int = 3,
    min_branches: int = 2,
    min_nodes_per_branch: int = 1,
    min_elapsed_ratio: float = 0.25,
    max_elapsed_ratio: float = 0.90,
    stagnation_window: int = 5,
    maximize: bool = True,
) -> bool:
    """MLEvolve cross-branch fusion trigger: window + branch diversity + global stagnation."""
    if fusion_count >= max_fusions:
        return False
    if not (min_elapsed_ratio <= elapsed_ratio <= max_elapsed_ratio):
        return False

    by_branch: Dict[int, int] = {}
    for node in nodes:
        if not node.is_buggy and node.metric is not None:
            by_branch[node.branch_id] = by_branch.get(node.branch_id, 0) + 1
    qualified = sum(1 for cnt in by_branch.values() if cnt >= min_nodes_per_branch)
    if qualified < min_branches:
        return False
    return is_globally_stagnant(nodes, window_size=stagnation_window, maximize=maximize)
