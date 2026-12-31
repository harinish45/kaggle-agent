"""Pure APEX-10 orchestration logic (zero I/O): ROUTER-10, 40% kill-switch, and META-EVALUATOR."""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

_TABULAR_LIKE = frozenset({"tabular", "structured", "lite", "small"})


def bucket_rows(n_rows: int) -> str:
    """Bucket dataset row count into a stable task-signature token."""
    if n_rows < 1_000:
        return "xs"
    if n_rows < 10_000:
        return "sm"
    if n_rows < 100_000:
        return "md"
    if n_rows < 1_000_000:
        return "lg"
    return "xl"


def bucket_cols(n_cols: int) -> str:
    """Bucket dataset column count into a stable task-signature token."""
    if n_cols < 15:
        return "narrow"
    if n_cols < 100:
        return "medium"
    if n_cols < 500:
        return "wide"
    return "ultra"


def build_task_signature(
    domain: str,
    metric: str,
    n_rows: int,
    n_cols: int,
    has_public_nb: bool,
) -> str:
    """ROUTER-10 canonical signature: <domain>/<metric>/<n_rows_bucket>/<n_cols_bucket>/<has_public_nb>."""
    d = domain.strip().lower().replace(" ", "_")
    m = metric.strip().lower().replace(" ", "_")
    return f"{d}/{m}/{bucket_rows(n_rows)}/{bucket_cols(n_cols)}/{str(has_public_nb).lower()}"


def _default_pair(domain: str) -> Tuple[str, str]:
    d = domain.strip().lower()
    if d in {"tabular", "structured"}:
        return ("autokaggle", "mlexpert")
    if d in {"cv", "vision", "detection", "segmentation", "nlp", "text"}:
        return ("mlevolve", "aibuildai")
    if d in {"audio", "signal"}:
        return ("loongflow", "mlevolve")
    if d in {"lite", "small"}:
        return ("mlexpert", "mle_star")
    if d in {"ensemble", "meta"}:
        return ("loongflow", "mlevolve")
    return ("mlevolve", "mlexpert")


def route_apex(
    *,
    domain: str,
    metric: str,
    n_rows: int,
    n_cols: int,
    has_public_nb: bool = False,
    deadline_days: float = 14.0,
    has_gpu: bool = False,
    budget_hours: float = 4.0,
    prior_winner: Optional[str] = None,
    learned_weights: Optional[Mapping[str, float]] = None,
) -> dict:
    """ROUTER-10 strict JSON decision: never returns identical primary & challenger."""
    d = domain.strip().lower()
    signature = build_task_signature(domain, metric, n_rows, n_cols, has_public_nb)
    primary, challenger = _default_pair(domain)
    reasons: List[str] = []
    confidence = 0.60

    if prior_winner:
        if primary != prior_winner:
            challenger = primary
            primary = prior_winner
        reasons.append(f"prior winner '{prior_winner}' exists for signature")
        confidence = 0.85
    elif has_public_nb and deadline_days < 7.0:
        primary, challenger = "comind", "researchforge"
        reasons.append("has_public_nb=true and deadline<7d -> comind primary")
        confidence = 0.80
    elif d in _TABULAR_LIKE and n_rows < 10_000 and not has_gpu:
        # Fixes R3: small-row CPU rule applies to tabular/lite, NOT CV/NLP image/text sets.
        primary = "mlexpert"
        challenger = "mle_star" if budget_hours <= 4.0 else "autokaggle"
        reasons.append("tabular/lite with n_rows<10k and no GPU -> mlexpert primary")
        confidence = 0.78
    elif budget_hours < 4.0:
        primary, challenger = "mlexpert", "mle_star"
        reasons.append("budget<4h -> lightweight mlexpert + mle_star")
        confidence = 0.75
    else:
        reasons.append(f"default heuristic for domain={domain}")

    if learned_weights:
        ranked = sorted(learned_weights.items(), key=lambda kv: kv[1], reverse=True)
        # Reachable threshold (> 0.60 with n=5 Laplace smoothing once >= 2 wins exist).
        if ranked and ranked[0][0] != primary and ranked[0][1] > 0.60 and not prior_winner:
            challenger = primary
            primary = ranked[0][0]
            reasons.append(f"learned weight override -> {primary} ({ranked[0][1]:.3f})")

    if primary == challenger:
        challenger = "mle_star" if primary != "mle_star" else "researchforge"

    return {
        "primary": primary,
        "challenger": challenger,
        "reason": "; ".join(reasons),
        "confidence": round(confidence, 2),
        "signature": signature,
        "safetyGate": "researchforge",
    }


def should_kill_primary(
    elapsed_ratio: float,
    on_pace_to_improve: bool,
    kill_switch_ratio: float = 0.40,
) -> dict:
    """APEX-10 40% kill-switch rule: cut losing primaries early and shift compute to challenger."""
    kill = (elapsed_ratio >= kill_switch_ratio) and (not on_pace_to_improve)
    return {
        "killPrimary": kill,
        "handoffTo": "challenger" if kill else "primary",
        "elapsedRatio": round(elapsed_ratio, 3),
        "killSwitchRatio": kill_switch_ratio,
        "reason": (
            f"Primary behind pace at {elapsed_ratio:.0%} budget (>= {kill_switch_ratio:.0%}) — kill and hand off."
            if kill
            else "Primary continues within budget/pace guardrails."
        ),
    }


def laplace_smoothed_medal_rate(
    wins: int,
    runs: int,
    prior_rate: float = 0.5,
    smoothing_n: int = 5,
) -> float:
    """Shrink observed medal rate toward prior with n=5 Laplace smoothing."""
    if smoothing_n < 0 or runs < 0 or wins < 0:
        raise ValueError("wins, runs, and smoothing_n must be non-negative")
    return round((wins + smoothing_n * prior_rate) / (runs + smoothing_n), 4)


def run_meta_evaluator(
    memory_records: Sequence[dict],
    previous_weights: Optional[Mapping[str, Mapping[str, float]]] = None,
    smoothing_n: int = 5,
    prior_rate: float = 0.5,
) -> dict:
    """META-EVALUATOR: compute repo x signature smoothed medal-rate matrix and weight diffs."""
    runs_by_pair: Dict[Tuple[str, str], int] = {}
    wins_by_pair: Dict[Tuple[str, str], int] = {}
    overall_runs: Dict[str, int] = {}
    overall_wins: Dict[str, int] = {}
    unsolved_sigs: List[str] = []

    for rec in memory_records:
        sig = str(rec.get("task_signature", "unknown"))
        winner = rec.get("winner")
        tried = list(rec.get("specialists_tried", []))
        if not winner:
            unsolved_sigs.append(sig)
        for repo in tried:
            pair = (repo, sig)
            runs_by_pair[pair] = runs_by_pair.get(pair, 0) + 1
            overall_runs[repo] = overall_runs.get(repo, 0) + 1
            if repo == winner:
                wins_by_pair[pair] = wins_by_pair.get(pair, 0) + 1
                overall_wins[repo] = overall_wins.get(repo, 0) + 1

    new_weights: Dict[str, Dict[str, float]] = {}
    diffs: List[dict] = []
    prev = previous_weights or {}
    for (repo, sig), runs in sorted(runs_by_pair.items()):
        wins = wins_by_pair.get((repo, sig), 0)
        rate = laplace_smoothed_medal_rate(wins, runs, prior_rate=prior_rate, smoothing_n=smoothing_n)
        new_weights.setdefault(sig, {})[repo] = rate
        old_val = prev.get(sig, {}).get(repo)
        if old_val != rate:
            diffs.append({"signature": sig, "repo": repo, "old": old_val, "new": rate})

    never_won = sorted(
        repo for repo, r in overall_runs.items() if r >= 3 and overall_wins.get(repo, 0) == 0
    )
    top_overall = None
    if overall_runs:
        scored = [
            (laplace_smoothed_medal_rate(overall_wins.get(repo, 0), r, prior_rate, smoothing_n), repo)
            for repo, r in overall_runs.items()
        ]
        scored.sort(reverse=True)
        top_overall = {"repo": scored[0][1], "smoothedMedalRate": scored[0][0]}

    return {
        "competitionsEvaluated": len(memory_records),
        "weights": new_weights,
        "diffs": diffs,
        "deprecationFlags": never_won,
        "unsolvedSignatures": sorted(set(unsolved_sigs)),
        "topSpecialistOverall": top_overall,
    }
