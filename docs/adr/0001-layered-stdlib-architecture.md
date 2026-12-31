# ADR 0001: Layered Zero-Dependency Python Stdlib Architecture

- **Status:** Accepted
- **Date:** 2026-12-31
- **Layers:** L1–L7

## Context
`MSNP1381/kaggle-Agent` requires MongoDB, Chroma, OpenAI embeddings, Docker Compose, Jupyter/E2B, and LangChain/LangGraph, preventing lightweight drop-in usage inside CLI coding agents (Claude Code, Codex, OpenCode, Gemini CLI, Antigravity).

## Decision
Re-architect the core engine in Python 3.11+ stdlib only, organized into strict L1–L7 packages with AST-enforced inward dependency rules. Use SQLite WAL for durable memory and BM25 lexical scoring for offline episode/lesson retrieval.

## Consequences
- Zero `pip install` dependency friction and instant cold start.
- Pure domain/policy/strategy layers (L3–L5) are deterministically testable without mocks.
- Plugin works identically across every CLI agent that can execute shell commands.
