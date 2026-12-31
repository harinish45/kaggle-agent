"""L4 immutable models for the 10-specialist meta-orchestrator, Idea Pool, and submission gate."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class TaskModality(str, Enum):
    """Competition modality used by the Layer 1 task router."""

    TABULAR = "TABULAR"
    CV = "CV"
    NLP = "NLP"
    AUDIO = "AUDIO"
    TIME_SERIES = "TIME_SERIES"
    MULTIMODAL = "MULTIMODAL"
    LITE = "LITE"
    COLD_START = "COLD_START"


class SearchStrategy(str, Enum):
    """Primary exploration strategy contributed by each specialist."""

    MCGS = "MCGS"
    PES = "PES"
    SEARCH_REFINE = "SEARCH_REFINE"
    PHASED = "PHASED"
    COMMUNITY = "COMMUNITY"
    KEEP_REVERT = "KEEP_REVERT"
    FACTORY = "FACTORY"


class GateVerdict(str, Enum):
    """ResearchForge keep-or-revert verdict."""

    KEEP = "KEEP"
    REVERT = "REVERT"


class ApprovalStatus(str, Enum):
    """Human-in-the-loop Kaggle submission approval state."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class SpecialistSpec:
    """Declarative specification for one specialist module in the portfolio."""

    specialist_id: str
    name: str
    repo_url: str
    specialty: str
    proven_strength: str
    lifted_component: str
    primary_modalities: Tuple[TaskModality, ...]
    search_strategy: SearchStrategy
    license_note: str
    compute_tier: str

    def to_dict(self) -> dict:
        return {
            "id": self.specialist_id,
            "name": self.name,
            "repoUrl": self.repo_url,
            "specialty": self.specialty,
            "provenStrength": self.proven_strength,
            "liftedComponent": self.lifted_component,
            "modalities": [m.value for m in self.primary_modalities],
            "searchStrategy": self.search_strategy.value,
            "license": self.license_note,
            "computeTier": self.compute_tier,
        }


@dataclass(frozen=True)
class ArtifactContract:
    """Shared artifact interface between specialists (no forced code merging)."""

    competition: str
    data_path: str
    eval_script: str
    submission_file: str

    def to_dict(self) -> dict:
        return {
            "competition": self.competition,
            "dataPath": self.data_path,
            "evalScript": self.eval_script,
            "submissionFile": self.submission_file,
        }


@dataclass(frozen=True)
class RouteDecision:
    """Output of the Layer 1 task router."""

    modality: TaskModality
    is_live: bool
    is_cold_start: bool
    is_lite: bool
    primary_specialist: str
    secondary_specialists: Tuple[str, ...]
    safety_gate: str
    rationale: str
    artifacts: ArtifactContract

    def to_dict(self) -> dict:
        return {
            "modality": self.modality.value,
            "flags": {
                "live": self.is_live,
                "coldStart": self.is_cold_start,
                "lite": self.is_lite,
            },
            "primarySpecialist": self.primary_specialist,
            "secondarySpecialists": list(self.secondary_specialists),
            "safetyGate": self.safety_gate,
            "rationale": self.rationale,
            "artifacts": self.artifacts.to_dict(),
        }


@dataclass(frozen=True)
class IdeaEntry:
    """CoMind-inspired Idea Pool / Report Pool entry from notebooks or discussions."""

    idea_id: str
    competition: str
    source_type: str
    title: str
    summary: str
    score_hint: Optional[float]
    adopted: bool
    created_at: str

    def to_dict(self) -> dict:
        return {
            "ideaId": self.idea_id,
            "competition": self.competition,
            "sourceType": self.source_type,
            "title": self.title,
            "summary": self.summary,
            "scoreHint": self.score_hint,
            "adopted": self.adopted,
            "createdAt": self.created_at,
        }


@dataclass(frozen=True)
class ExperimentGateRecord:
    """ResearchForge keep-or-revert experiment record with human submission approval gate."""

    gate_id: str
    competition: str
    specialist_id: str
    metric_before: float
    metric_after: float
    metric_gain: float
    verdict: GateVerdict
    approval_status: ApprovalStatus
    submission_file: str
    reason: str
    created_at: str

    def to_dict(self) -> dict:
        return {
            "gateId": self.gate_id,
            "competition": self.competition,
            "specialistId": self.specialist_id,
            "metricBefore": self.metric_before,
            "metricAfter": self.metric_after,
            "metricGain": round(self.metric_gain, 6),
            "verdict": self.verdict.value,
            "approvalStatus": self.approval_status.value,
            "submissionFile": self.submission_file,
            "reason": self.reason,
            "createdAt": self.created_at,
        }


@dataclass(frozen=True)
class RouterWeight:
    """Learned router weight per (modality, specialist_id) updated by the meta-evaluator."""

    modality: TaskModality
    specialist_id: str
    weight: float
    runs: int
    wins: int
    updated_at: str

    def to_dict(self) -> dict:
        return {
            "modality": self.modality.value,
            "specialistId": self.specialist_id,
            "weight": round(self.weight, 4),
            "runs": self.runs,
            "wins": self.wins,
            "updatedAt": self.updated_at,
        }
