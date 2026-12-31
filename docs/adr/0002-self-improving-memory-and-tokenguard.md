# ADR 0002: Self-Improving Memory Loop & Offline TokenGuard

- **Status:** Accepted
- **Date:** 2026-12-31
- **Layers:** L3, L4, L5, L6, L1

## Context
In upstream `kaggle-Agent`, few-shot retrieval, document RAG, and replanning were commented out, and tool outputs were silently truncated to 300 characters.

## Decision
1. Every iteration records an immutable `Episode`, updates rolling EMA `StrategyStats` (`reward_per_1k_tokens`), extracts/reinforces a `Lesson` with Laplace-smoothed confidence, and classifies strategies as `PROMOTED`, `CANDIDATE`, or `DEMOTED`.
2. Every context dispatch passes through offline `PreflightGuard` (`ALLOW | SHRINK | REJECT`), enforcing `input_budget = context_window - output_reserve - ceil(margin)` and rolling `SessionLedger` caps.

## Consequences
- Every run improves future plans and avoids repeating losing strategies.
- Zero silent truncation and deterministic exit codes (`0`, `1`, `2`).
