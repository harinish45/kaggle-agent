"""L3 pure registry of all 10 specialists, learned task router, and keep-or-revert gate."""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from kaggle_agent.l4_model.memory import MetricDirection
from kaggle_agent.l4_model.specialists import (
    ArtifactContract,
    GateVerdict,
    RouteDecision,
    RouterWeight,
    SearchStrategy,
    SpecialistSpec,
    TaskModality,
)

SPECIALIST_REGISTRY: Tuple[SpecialistSpec, ...] = (
    SpecialistSpec(
        specialist_id="mlevolve",
        name="MLEvolve",
        repo_url="https://github.com/InternScience/MLEvolve",
        specialty="Progressive Monte Carlo Graph Search + self-evolving multi-agent",
        proven_strength="#1 on full MLE-bench (65.3% medal rate, 12h budget)",
        lifted_component="MCGS search engine, cross-branch fusion, retrospective memory",
        primary_modalities=(TaskModality.CV, TaskModality.NLP, TaskModality.AUDIO, TaskModality.MULTIMODAL),
        search_strategy=SearchStrategy.MCGS,
        license_note="Verify upstream repo license before redistribution",
        compute_tier="high (GPU recommended)",
    ),
    SpecialistSpec(
        specialist_id="mlexpert",
        name="MLExpert",
        repo_url="https://github.com/InternScience/MLExpert",
        specialty="35B MoE agentic model for long-horizon MLE",
        proven_strength="72.7% medal rate on MLE-Bench Lite; 69.7% with Claude Code",
        lifted_component="Kaggle-MLE Factory (slug-to-executable-task pipeline) & WIRL recipe",
        primary_modalities=(TaskModality.LITE, TaskModality.TABULAR),
        search_strategy=SearchStrategy.FACTORY,
        license_note="Code vs 35B model weights carry separate terms — verify before shipping",
        compute_tier="medium-high (model weights require GPU)",
    ),
    SpecialistSpec(
        specialist_id="comind",
        name="CoMind",
        repo_url="https://github.com/comind-ml/CoMind",
        specialty="Community-driven agent ingesting public notebooks & discussions",
        proven_strength="Top 5% on 3 live Kaggle leaderboards; top 1% on one",
        lifted_component="Idea Pool / Report Pool & community knowledge retrieval",
        primary_modalities=(TaskModality.TABULAR, TaskModality.CV, TaskModality.NLP, TaskModality.MULTIMODAL),
        search_strategy=SearchStrategy.COMMUNITY,
        license_note="Verify upstream repo license before redistribution",
        compute_tier="low-medium",
    ),
    SpecialistSpec(
        specialist_id="kapso",
        name="Kapso",
        repo_url="https://github.com/Leeroo-AI/kapso",
        specialty="Knowledge-grounded campaign engine, model-agnostic",
        proven_strength="#1 among open-source systems on MLE-bench",
        lifted_component="Campaign/experience bank & composable CLI runner harness",
        primary_modalities=(TaskModality.TABULAR, TaskModality.CV, TaskModality.NLP),
        search_strategy=SearchStrategy.PHASED,
        license_note="Verify upstream repo license before redistribution",
        compute_tier="very high (ref run: 1x H100, 24 vCPU, 150GB RAM, 24h/comp)",
    ),
    SpecialistSpec(
        specialist_id="loongflow",
        name="LoongFlow",
        repo_url="https://github.com/baidu-baige/LoongFlow",
        specialty="Plan-Execute-Summary (PES) evolutionary search",
        proven_strength="22-26 Gold Medals across 40-48 Kaggle competitions",
        lifted_component="PES cognitive loop to escape local optima alongside MCGS",
        primary_modalities=(TaskModality.TABULAR, TaskModality.TIME_SERIES, TaskModality.MULTIMODAL),
        search_strategy=SearchStrategy.PES,
        license_note="Verify upstream repo license before redistribution",
        compute_tier="high",
    ),
    SpecialistSpec(
        specialist_id="aibuildai",
        name="AI-Build-AI",
        repo_url="https://github.com/aibuildai/AI-Build-AI",
        specialty="Autonomous model-building agent with manager orchestration",
        proven_strength="63.1% full MLE-Bench medal rate in reported evaluations",
        lifted_component="Manager-agent orchestration & full-pipeline task decomposition",
        primary_modalities=(TaskModality.CV, TaskModality.NLP, TaskModality.AUDIO),
        search_strategy=SearchStrategy.PHASED,
        license_note="Verify upstream repo license before redistribution",
        compute_tier="high",
    ),
    SpecialistSpec(
        specialist_id="mle_star",
        name="MLE-STAR",
        repo_url="https://github.com/google/adk-samples",
        specialty="Web-search + targeted code-block refinement",
        proven_strength="64% medal rate on MLE-bench in original paper",
        lifted_component="Fast cold-start search-then-refine module",
        primary_modalities=(TaskModality.COLD_START, TaskModality.TABULAR, TaskModality.NLP),
        search_strategy=SearchStrategy.SEARCH_REFINE,
        license_note="Apache-2.0 (google/adk-samples)",
        compute_tier="low-medium",
    ),
    SpecialistSpec(
        specialist_id="autokaggle",
        name="AutoKaggle",
        repo_url="https://github.com/multimodal-art-projection/AutoKaggle",
        specialty="Five cooperating agents for tabular competitions",
        proven_strength="Strong six-phase tabular pipeline",
        lifted_component="Six-phase multi-agent decomposition for structured data",
        primary_modalities=(TaskModality.TABULAR, TaskModality.TIME_SERIES),
        search_strategy=SearchStrategy.PHASED,
        license_note="Verify upstream repo license before redistribution",
        compute_tier="low-medium",
    ),
    SpecialistSpec(
        specialist_id="researchforge",
        name="ResearchForge",
        repo_url="https://github.com/forger-labs-hq/researchforge",
        specialty="Human-in-the-loop autoresearch & hourly Kaggle notebook tracking",
        proven_strength="Safe score tracking adopting/merging public notebooks",
        lifted_component="Keep-or-revert experiment loop & submission approval gate",
        primary_modalities=(TaskModality.TABULAR, TaskModality.CV, TaskModality.NLP, TaskModality.TIME_SERIES),
        search_strategy=SearchStrategy.KEEP_REVERT,
        license_note="Verify upstream repo license before redistribution",
        compute_tier="low",
    ),
    SpecialistSpec(
        specialist_id="automlgen",
        name="AutoMLGen (InternAgent)",
        repo_url="https://github.com/Alpha-Innovator/InternAgent",
        specialty="Foundational MCGS coding agent with domain knowledge base",
        proven_strength="Predecessor architecture to MLEvolve",
        lifted_component="Reusable domain knowledge base prior-guidance layer",
        primary_modalities=(TaskModality.TABULAR, TaskModality.CV, TaskModality.NLP),
        search_strategy=SearchStrategy.MCGS,
        license_note="Verify upstream repo license before redistribution",
        compute_tier="medium",
    ),
)

SPECIALIST_MAP: Mapping[str, SpecialistSpec] = {
    spec.specialist_id: spec for spec in SPECIALIST_REGISTRY
}

_BASE_PRIORITIES: Dict[TaskModality, Tuple[str, ...]] = {
    TaskModality.TABULAR: ("autokaggle", "mlexpert", "loongflow", "kapso", "automlgen"),
    TaskModality.TIME_SERIES: ("loongflow", "autokaggle", "mlevolve", "kapso"),
    TaskModality.CV: ("mlevolve", "aibuildai", "kapso", "automlgen"),
    TaskModality.NLP: ("mlevolve", "aibuildai", "kapso", "mle_star"),
    TaskModality.AUDIO: ("mlevolve", "aibuildai", "kapso"),
    TaskModality.MULTIMODAL: ("mlevolve", "loongflow", "aibuildai", "kapso"),
    TaskModality.LITE: ("mlexpert", "mle_star", "autokaggle"),
    TaskModality.COLD_START: ("mle_star", "mlexpert", "automlgen"),
}


def classify_and_route(
    *,
    competition: str,
    modality: TaskModality,
    is_live: bool = False,
    is_cold_start: bool = False,
    is_lite: bool = False,
    learned_weights: Sequence[RouterWeight] = (),
    data_path: str = "./data/train.csv",
    eval_script: str = "./eval.py",
    submission_file: str = "./submission.csv",
) -> RouteDecision:
    """Route a competition using rule-based priors refined by learned router weights."""
    candidates: List[str] = []
    reasons: List[str] = []

    if is_cold_start:
        candidates.append("mle_star")
        reasons.append("cold-start flag prioritizes MLE-STAR web-search-then-refine")
    if is_lite:
        candidates.append("mlexpert")
        reasons.append("lite flag prioritizes MLExpert (72.7% MLE-Bench Lite medal rate)")
    if is_live:
        candidates.append("comind")
        reasons.append("live competition activates CoMind community Idea Pool retrieval")

    for spec_id in _BASE_PRIORITIES.get(modality, ("mlevolve", "kapso")):
        if spec_id not in candidates:
            candidates.append(spec_id)
    reasons.append(f"modality={modality.value} priors applied")

    weight_lookup: Dict[str, float] = {
        w.specialist_id: w.weight
        for w in learned_weights
        if w.modality == modality
    }

    # Combine base rank order with learned EMA weight delta (higher weight wins).
    scored: List[Tuple[float, int, str]] = []
    for idx, spec_id in enumerate(candidates):
        base_score = 1.0 - (idx * 0.12)
        learned_bonus = weight_lookup.get(spec_id, 0.0)
        scored.append((base_score + learned_bonus, -idx, spec_id))
    scored.sort(reverse=True)

    ordered = [spec_id for _, _, spec_id in scored]
    primary = ordered[0]
    secondary = tuple(ordered[1:4])
    if weight_lookup:
        reasons.append("adjusted with learned meta-evaluator router weights")

    return RouteDecision(
        modality=modality,
        is_live=is_live,
        is_cold_start=is_cold_start,
        is_lite=is_lite,
        primary_specialist=primary,
        secondary_specialists=secondary,
        safety_gate="researchforge",
        rationale="; ".join(reasons),
        artifacts=ArtifactContract(
            competition=competition,
            data_path=data_path,
            eval_script=eval_script,
            submission_file=submission_file,
        ),
    )


def decide_keep_or_revert(
    metric_before: float,
    metric_after: float,
    direction: MetricDirection = MetricDirection.MAXIMIZE,
    min_delta: float = 1e-4,
    leakage_detected: bool = False,
) -> Tuple[GateVerdict, float, str]:
    """Pure ResearchForge keep-or-revert experiment gate."""
    raw_delta = metric_after - metric_before
    gain = raw_delta if direction == MetricDirection.MAXIMIZE else -raw_delta
    if leakage_detected:
        return GateVerdict.REVERT, gain, "Leakage flag detected — auto-revert."
    if gain > min_delta:
        return GateVerdict.KEEP, gain, f"Verified gain {gain:+.6f} > min_delta {min_delta}."
    return GateVerdict.REVERT, gain, f"No improvement ({gain:+.6f} <= {min_delta}) — revert."
