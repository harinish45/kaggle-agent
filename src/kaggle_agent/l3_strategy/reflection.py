"""Pure error categorization with exception-class parsing, word boundaries, and exit codes."""

from __future__ import annotations

import re
from typing import Optional

from kaggle_agent.l4_model.memory import Episode, ErrorCategory, Outcome

_EXCEPTION_MAP: tuple[tuple[re.Pattern[str], ErrorCategory], ...] = (
    (re.compile(r"\b(?:MemoryError|OutOfMemoryError)\b"), ErrorCategory.MEMORY),
    (re.compile(r"\bTimeout(?:Error|Expired)\b"), ErrorCategory.TIMEOUT),
    (re.compile(r"\bKeyError\b"), ErrorCategory.MISSING_COLUMN),
    (re.compile(r"\b(?:ModuleNotFoundError|ImportError)\b"), ErrorCategory.IMPORT),
    (re.compile(r"\b(?:SyntaxError|IndentationError|NameError)\b"), ErrorCategory.SYNTAX),
    (re.compile(r"\b(?:TypeError)\b"), ErrorCategory.DTYPE),
)

_ERROR_PATTERNS: tuple[tuple[ErrorCategory, re.Pattern[str]], ...] = (
    (ErrorCategory.MEMORY, re.compile(r"\b(?:out of memory|oom|cuda out of memory|killed|sigkill)\b", re.I)),
    (ErrorCategory.TIMEOUT, re.compile(r"\b(?:timeout|timed out|deadline exceeded)\b", re.I)),
    (ErrorCategory.LEAKAGE, re.compile(r"\b(?:target leakage|data leakage|leakage|future data|fit_transform on full)\b", re.I)),
    (ErrorCategory.MISSING_COLUMN, re.compile(r"\b(?:not in index|missing column|no column|column .+ not found)\b", re.I)),
    (ErrorCategory.SHAPE, re.compile(r"\b(?:shape mismatch|dimension mismatch|operands could not be broadcast|found input variables with inconsistent numbers of samples|found array with 0 sample|shapes .+ not aligned|x has \d+ features|expecting \d+ features)\b", re.I)),
    (ErrorCategory.DTYPE, re.compile(r"\b(?:could not convert string|invalid dtype|contains nan|input contains infinity|inf values)\b", re.I)),
    (ErrorCategory.IMPORT, re.compile(r"\bno module named\b", re.I)),
    (ErrorCategory.SYNTAX, re.compile(r"\b(?:invalid syntax|unexpected indent|is not defined)\b", re.I)),
)

_EXIT_CODE_MAP: dict[int, ErrorCategory] = {
    137: ErrorCategory.MEMORY,
    -9: ErrorCategory.MEMORY,
    124: ErrorCategory.TIMEOUT,
}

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


def categorize_error(error_message: str, exit_code: Optional[int] = None) -> ErrorCategory:
    """Categorize execution errors via exit code, exception class name, then word-boundary regex."""
    if exit_code is not None and exit_code in _EXIT_CODE_MAP:
        return _EXIT_CODE_MAP[exit_code]
    if not error_message or not error_message.strip():
        return ErrorCategory.NONE
    for pat, cat in _EXCEPTION_MAP:
        if pat.search(error_message):
            return cat
    for cat, pat in _ERROR_PATTERNS:
        if pat.search(error_message):
            return cat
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
