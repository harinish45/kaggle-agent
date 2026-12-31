"""Pure task-factory, 6-phase tabular pipeline, cold-start queries, and domain priors.

Lifted concepts from:
- InternScience/MLExpert (Kaggle-MLE Factory)
- multimodal-art-projection/AutoKaggle (6-phase tabular multi-agent pipeline)
- google/adk-samples MLE-STAR (cold-start search-then-refine queries)
- Alpha-Innovator/InternAgent AutoMLGen (domain knowledge base priors)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from kaggle_agent.l4_model.specialists import TaskModality


@dataclass(frozen=True)
class AutoKagglePhase:
    """One phase of AutoKaggle's 6-phase tabular pipeline."""

    order: int
    phase: str
    owner_role: str
    deliverable: str

    def to_dict(self) -> dict:
        return {
            "order": self.order,
            "phase": self.phase,
            "ownerRole": self.owner_role,
            "deliverable": self.deliverable,
        }


AUTOKAGGLE_PHASES: Tuple[AutoKagglePhase, ...] = (
    AutoKagglePhase(1, "background_understanding", "Reader", "Metric definition, target type, submission schema, leakage checklist"),
    AutoKagglePhase(2, "preliminary_eda", "Planner+Developer", "Missingness, outliers, cardinality, target distribution, train/test shift"),
    AutoKagglePhase(3, "data_cleaning", "Developer+Reviewer", "Leak-free imputation, duplicate check, dtype coercion, outlier strategy"),
    AutoKagglePhase(4, "feature_engineering", "Developer+Reviewer", "Domain interactions, ratios, aggregations, encodings fit inside CV folds"),
    AutoKagglePhase(5, "model_build_validate", "Developer+Reviewer", "Diverse model families, aligned OOF predictions, tuned hyperparameters"),
    AutoKagglePhase(6, "prediction_submission", "Summarizer", "Ensembling, metric-aligned post-processing, submission integrity verification"),
)


def build_cold_start_queries(competition: str, modality: TaskModality, metric: str) -> List[str]:
    """MLE-STAR style search-then-refine queries for unfamiliar competitions."""
    mod = modality.value.lower().replace("_", " ")
    return [
        f"kaggle {competition} winning solution {metric}",
        f"best feature engineering techniques for {mod} {metric}",
        f"state of the art model ensemble {mod} tabular competition",
        f"common leakage pitfalls and validation strategy {mod}",
    ]


def domain_priors(modality: TaskModality) -> List[str]:
    """AutoMLGen-inspired reusable domain knowledge priors per modality."""
    if modality in (TaskModality.TABULAR, TaskModality.LITE):
        return [
            "Start with leak-free StratifiedKFold/KFold matching target distribution; save aligned OOF arrays immediately.",
            "Benchmark 3+ distinct families (GBDT: LightGBM/CatBoost/XGBoost, linear/kernel, neural/KNN) before heavy tuning.",
            "For small tabular datasets (<2000 rows), use repeated CV or nested CV to avoid overfitting post-processing.",
            "Test class-weighted or threshold-optimized post-processing strictly inside outer CV folds.",
        ]
    if modality == TaskModality.TIME_SERIES:
        return [
            "Use strictly temporal/GroupKFold validation; never leak future rows via random splits or global scalers.",
            "Build lag, rolling-window, expanding-mean, and calendar/cyclical features shifted to avoid target leakage.",
        ]
    if modality == TaskModality.CV:
        return [
            "Verify image sizes, channel statistics, class imbalance, and duplicate images across train/val folds.",
            "Combine pretrained backbones with cosine LR schedule, mixed precision, augmentations, and TTA.",
        ]
    if modality == TaskModality.NLP:
        return [
            "Use Group/Stratified CV to prevent near-duplicate text leakage between folds.",
            "Blend TF-IDF + linear/Ridge models with fine-tuned transformer OOF probabilities.",
        ]
    if modality == TaskModality.AUDIO:
        return [
            "Split by recording/speaker/session ID; test log-mel spectrograms with SpecAugment and pretrained audio encoders.",
        ]
    return [
        "Lock down leak-free CV and a verified baseline submission before branching into advanced models.",
    ]


def build_task_factory_spec(
    *,
    competition: str,
    modality: TaskModality,
    metric: str,
    direction: str,
    data_path: str,
    target_column: str,
    submission_file: str,
) -> dict:
    """MLExpert Kaggle-MLE Factory descriptor converting a slug into a structured task spec."""
    return {
        "competition": competition,
        "modality": modality.value,
        "metric": metric,
        "direction": direction,
        "dataPath": data_path,
        "targetColumn": target_column,
        "submissionFile": submission_file,
        "phases": [p.to_dict() for p in AUTOKAGGLE_PHASES],
        "coldStartQueries": build_cold_start_queries(competition, modality, metric),
        "domainPriors": domain_priors(modality),
    }
