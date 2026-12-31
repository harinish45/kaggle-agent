"""Pure error categorization and lesson-rule extraction heuristics."""

from __future__ import annotations

from kaggle_agent.l4_model.memory import Episode, ErrorCategory, Outcome

_ERROR_PATTERNS: tuple[tuple[ErrorCategory, tuple[str, ...]], ...] = (
    (ErrorCategory.MEMORY, ("memoryerror", "out of memory", "oom", "killed")),
    (ErrorCategory.LEAKAGE, ("leakage", "target leak", "future data", "fit_transform on full")),
    (ErrorCategory.SHAPE, ("shape", "dimension", "mismatch", "broadcast", "x has", "features")),
    (ErrorCategory.MISSING_COLUMN, ("keyerror", "not in index", "missing column", "no column")),
    (ErrorCategory.DTYPE, ("dtype", "could not convert string", "nan", "inf", "typeerror")),
    (ErrorCategory.TIMEOUT, ("timeout", "timed out", "deadline")),
    (ErrorCategory.IMPORT, ("modulenotfounderror", "importerror", "no module named")),
    (ErrorCategory.SYNTAX, ("syntaxerror", "indentationerror", "nameerror")),
)

_FAILURE_RULES: dict[ErrorCategory, str] = {
    ErrorCategory.MEMORY: "Downcast numeric dtypes (float32/int32) and process batches or reduce n_estimators/max_bin.",
    ErrorCategory.LEAKAGE: "Fit all imputers, scalers, encoders, and feature selectors strictly inside each CV fold.",
    ErrorCategory.SHAPE: "Assert train/val/test feature column order and shape alignment before fitting and predicting.",
    ErrorCategory.MISSING_COLUMN: "Guard column transformations with explicit column existence checks against train and test.",
    ErrorCategory.DTYPE: "Coerce object/string columns explicitly and verify zero NaN/Inf values before model fit.",
    ErrorCategory.TIMEOUT: "Smoke-test on a stratified subsample or 1 fold before scaling to full CV.",
    ErrorCategory.IMPORT: "Check installed packages before importing optional ML libraries; provide a stdlib/sklearn fallback.",
    ErrorCategory.SYNTAX: "Verify variable names and run `python -m py_compile` before executing long training scripts.",
    ErrorCategory.HYPERPARAM: "Tune one hyperparameter family at a time against fixed CV folds; revert if mean CV does not improve.",
    ErrorCategory.OTHER: "Isolate the failing step on a tiny slice, capture exact traceback, and keep one change per iteration.",
}


def categorize_error(error_message: str) -> ErrorCategory:
    """Deterministically categorize a Python/ML execution error message."""
    if not error_message or not error_message.strip():
        return ErrorCategory.NONE
    lower = error_message.lower()
    for category, patterns in _ERROR_PATTERNS:
        if any(pat in lower for pat in patterns):
            return category
    return ErrorCategory.OTHER


def extract_lesson_rule(episode: Episode) -> str:
    """Derive a concise reusable rule from an episode outcome."""
    if episode.outcome == Outcome.IMPROVED:
        gain = episode.metric_gain()
        return (
            f"Strategy '{episode.strategy_name}' improved {episode.metric_name} "
            f"by {gain:+.6f} on {episode.task_type} using ~{episode.tokens_used} tokens."
        )
    if episode.outcome == Outcome.SUCCEEDED:
        return (
            f"Strategy '{episode.strategy_name}' executed cleanly on {episode.task_type} "
            f"in {episode.iterations_to_pass} iteration(s)."
        )
    if episode.outcome == Outcome.REGRESSED:
        return (
            f"Avoid repeating '{episode.strategy_name}' unchanged on {episode.task_type}: "
            f"regressed {episode.metric_name} ({episode.metric_gain():+.6f})."
        )
    cat = episode.error_category
    if cat == ErrorCategory.NONE:
        cat = categorize_error(episode.error_message)
    return _FAILURE_RULES.get(cat, _FAILURE_RULES[ErrorCategory.OTHER])
