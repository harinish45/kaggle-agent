# Changelog

All notable changes to this project will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.5.5] - 2027-01-01

### Fixed
- **Item 6 / R9 / 2.1b (`compaction.py`):** In `_dedupe`, evicted earlier duplicates in place and appended protected latest `user`/`assistant` (and `PINNED`) turns at their original positions instead of relocating them to earlier slots, and kept protected latest turns even when their stripped content matches an earlier `PINNED` message.
- **R1 (`audit.py`):** Seeded `prev_count` from actual non-empty line count when appending to a pre-v0.5.4 log without an `.anchor` file so upgraded logs stay valid under `verify-audit`.
- **R2 (`audit.py`):** Failed closed on corrupt/malformed `.anchor` files in both `verify_chain()` and `emit()`, validated anchor schema, and wrote `.anchor` atomically via temp file + `fsync` + `os.replace`.
- **R3 (`store.py`):** Gated FTS5 backfill behind `COUNT(*)` / `NULL LIMIT 1` checks and materialized valid IDs in a `TEMP TABLE` inside `BEGIN IMMEDIATE`, eliminating the quadratic `CORRELATED SCALAR SUBQUERY` scan on every DB open and preventing concurrent double-backfills.
- **R4 / R5 (`self_improve.py`):** Added collision-checked backward-compatible lookup for legacy v0.5.3 `:`-joined lesson IDs on both idempotency replay and new episode recording so upgrades never crash or orphan accumulated evidence.
- **R6 (`audit.py`):** Extended PEM private-key redaction regex across the full key body up to the `-----END ... PRIVATE KEY-----` marker (or end of string).
- **R7 (`audit.py`):** Matched short secret tokens (`pwd`, `pass`, `auth`, `cvv`, `pin`, `ssn`, `signature`) on word boundaries so benign audit keys (`author`, `pinned`, `passenger_count`, `mapping`, `bypass`, `shipping`) keep their values.
- **R8 (`store.py`):** Wrapped `save_episode`, `upsert_strategy_stats`, `upsert_lesson`, `save_gate_record`, `set_gate_approval`, and `upsert_router_weight` with `commit`-aware rollback on exception so failed direct writes never leave an open transaction.

## [0.5.4] - 2027-01-01

### Fixed
- **P1 #1 (4.3 / 6.12):** Rejected non-finite `metric_before`/`metric_after`/`metric_std`/`signed_gain` (`NaN`, `±inf`) with `ValueError` and guarded `compute_episode_efficiency` against non-finite gains.
- **P1 #2 (2.7):** Keyed compaction drop tracking by `(id, position)` so duplicate message IDs can never drop a `PINNED` message.
- **P1 #3 (5.18):** Fail-closed in `approve_submission` when a `KEEP` gate has `NULL` `challenge_code`.
- **P1 #4 (5.10):** Added file-locked external `.anchor` (`events`, `head_hash`) to detect audit log tail truncation, deletion, and full wipe.
- **P2 (2.2b / 2.8 / 2.10):** Surrogate-safe hashing in `_content_hash`; protected latest user/assistant turn from `_dedupe`; required immediately preceding `assistant`/`tool` role in `_repair_orphan_tools`.
- **P2 (3.3 / 3.10):** Backfilled FTS5 rows with `NULL` `search_text`; rolled back on `save_idea` exception.
- **P2 (4.10 / 4.17 / 4.18):** JSON-encoded collision-free `lesson_key`; rejected `1e309`/`+inf`/`9e999` in non-prob `validate-submission`; reused encoding fallback in `validate_submission`.
- **P2 (5.4 / 5.5 / 6.7):** Added `sk_live_`, `github_pat_`, `xox[bpa]-`, `AIza...`, PEM private-key value patterns and `pwd`/`pass`/`auth`/`cvv`/`pin`/`ssn`/`signature` key tokens; added `errors="replace"` in `run`.

## [0.5.3] - 2027-01-01

### Fixed
- **M1:** Propagated `min_delta=1e-4` default to `MetaOrchestrator.propose_gate` and CLI `--min-delta`.
- **M2:** Redacted non-numeric containers (`dict`/`list`) and `bytes` under sensitive keys while allowing benign `strategy_key`/`dict_key`.
- **M3:** Replaced heuristic `avail_tok * 2.0` head-clip with exact binary search using `count_fn` so CJK and numeric dumps clip cleanly instead of rejecting.
- **#2:** Rejected contradictory `IMPROVED`/`REGRESSED` outcomes whose signed gain disagrees with metric direction.
- **#3:** Guarded empty/whitespace messages in `_summarize_consecutive_low` (no `IndexError`).
- **#4:** Hardened `validate-submission` against `NA`, `N/A`, `Infinity`, `-Infinity`, and `1e999`.
- **#5:** Quoted sanitized tokens in SQLite FTS5 queries so hyphens/commas never trigger `OperationalError`.
- **#6:** Removed `assert` on idempotency replay; fetched stats/lesson using existing episode metadata and raised `RuntimeError` if missing.
- **#7:** Returned `errorCategory: "NONE"` when `run` exits `0`.
- **#8 / N14:** Probed full CSV in 64 KB chunks so late non-UTF-8 bytes fall back cleanly to `latin-1`.

## [0.5.2] - 2027-01-01

### Fixed
- **N18 (Protected turn safety):** Compaction never drops the latest user/assistant turn or `Priority.HIGH` messages — it head-clips to fit remaining budget or fails closed (`REJECT`, exit `2`).
- **N2 (Partial-upgrade FTS5 backfill):** Backfills missing rows whenever `fts_count < row_count`, fixing `v0.4 -> v0.5.0 -> v0.5.2` upgrade paths.
- **N17 (Type-aware audit redaction):** Normalizes camelCase to snake_case and redacts string values for `secret`/`token`/`key`/`password`/`cookie`/`credential`/`authorization`/`prompt` keys while preserving numeric token metrics.
- **Finding 2 (Gate noise default):** Raised `decide_keep_or_revert` default `min_delta` from `0.0` to `1e-4`.
- **Finding 3 (EMA outlier clamping):** Clamped per-episode efficiency scores to `[-50.0, +50.0]`.
- **N13 (sklearn SHAPE regex):** Added `Found array with 0 sample` and `shapes ... not aligned`.
- **N19 (`SKILL.md` sync):** Documented `run`, `validate-submission`, `verify-audit`, `sessions`, `session-reset`, `record-usage`, `--confirm-code`, `doctor`, `master`, and `apex-*`.

## [0.5.1] - 2027-01-01

### Fixed
- **Finding A / N11:** Synced root `kaggle_agent.toml` and `EvolutionConfig` defaults to `min_promotion_runs = 5`, `promotion_min_success_rate = 0.65`, `gpt-5 = 400000/16384`.
- **Finding B / N4:** Added `sessions` and `session-reset [--session-id X]` CLI commands to clear `session_usage` without deleting memory tables.
- **N1:** Pushed `task_type` filter directly into SQLite FTS5 query in `search_episodes_fts`.
- **N2:** Automatic FTS5 backfill on startup/upgrade when legacy rows exist and FTS tables are empty.
- **N3:** Refined audit redaction to exact/suffix secret keys so numeric `tokens_before` / `tokens_after` / `tokens_used` counters remain auditable.
- **N5:** Made `tiktoken` strictly opt-in (`KAGGLE_AGENT_TOKENIZER=tiktoken`) to guarantee zero network I/O on the default guard path.
- **N6:** Protected `Priority.HIGH` and latest user/assistant turns from `_clip_oversized_non_pinned`.
- **G1 / N8:** Made `--confirm-code` mandatory in `approve` whenever a gate carries a stored challenge code.
- **N13 / Reflection:** Added `*.key` / `*.lock` to `.gitignore` and restored `X has N features` / `expecting N features` sklearn shape matching.

## [0.5.0] - 2027-01-01

### Fixed
- **B1/B20 (Persistent Session Ledger):** SQLite `session_usage` table wired into `PreflightGuard` and CLI `check`/`record-usage` so `max_session_tokens` persists across invocations.
- **B2/D7 (Approval Gate & Quota):** Added `approved_at`, `approved_by`, one-time `challenge_code`, terminal state machine, and transactional quota enforcement.
- **B3 (Concurrency):** `PRAGMA busy_timeout=5000` + `BEGIN IMMEDIATE` atomic transactions around episode/stats/lesson/router/approval writes.
- **B4/B5 (Audit Hardening):** Cross-platform file locking (`msvcrt`/`fcntl`), recursive key + regex secret value redaction, HMAC-SHA256 chaining, and `verify-audit` command.
- **B6 (Calibrated Estimator):** Class/script-weighted offline estimator (digits, punctuation, CJK, emoji) + optional `tiktoken` auto-detection.
- **B7 (Compaction Structure):** Progressive tool-output trimming, head/tail clipping for oversized non-pinned messages, last user/assistant turn protection, consecutive-only summarization, orphan tool repair, and O(n) dropping.
- **B8/B9/D1–D4 (CSV Profiler):** Raised `csv.field_size_limit`, encoding fallback (`utf-8-sig`/`latin-1`), explicit `truncated`/`uniqueCapped` flags, `__other__` target bucket, mixed-type threshold, and hard error on missing `--target`.
- **B10 (Error Reflection):** Exception-class parsing, word-boundary regexes, and process exit-code mapping (`137 -> MEMORY`, `124 -> TIMEOUT`).
- **B11–B15 (Self-Improvement):** UUID4 IDs, `SELECT COUNT(*)`, idempotency keys, separated POS/NEG lesson keys, failure-warning retrieval preservation, multiplicative BM25 gating, SQLite FTS5 indexing, fixed failure-penalty direction (S1), and verified-improvement promotion gate (S3).
- **B16/R1/R3 (APEX-10):** Append-only `.apex/memory/_history.jsonl`, signature traversal guard, domain-scoped CPU routing, and reachable learned override threshold.
- **B17/Q1–Q4 (Packaging & Licensing):** Packaged `defaults.toml` loaded via `importlib.resources`, unified version `0.5.0` + `--version`, `THIRD_PARTY_NOTICES.md`, and `sync-specialists` partial-clone cleanup + non-zero exit on failure.
- **B18 (REJECT Payload):** `master` and `check` emit minimal diagnostic JSON on `REJECT` and support `--output-file`.

### Added
- `validate-submission` command (row count, ID order/set, duplicates, NaNs/Infs, probability bounds).
- `run` command (executes local Python script with timeout, exit-code categorization, and JSON metric extraction).
- `verify-audit` and `record-usage` commands.
- Regression suite `tests/test_review_regressions.py`.

## [0.4.0] - 2026-12-31

### Added
- L2 filesystem adapter (`src/kaggle_agent/l2_adapter/specialists_fs.py`) with path-traversal protection inspecting locally installed specialist repos, licenses, READMEs, manifests, and entrypoints.
- L6 unified `MasterEngine` (`src/kaggle_agent/l6_guard/master.py`) combining all 10 specialists, safe CSV profiling, MLExpert/AutoKaggle/MLE-STAR/AutoMLGen factory specs, CoMind Idea Pool, self-improvement memory, MCGS/PES parameters, offline TokenGuard pre-flight (`ALLOW | SHRINK | REJECT`), and hash-chained audit logging.
- CLI subcommands `doctor` and `master` plus tests in `tests/test_master.py`.

## [0.3.0] - 2026-12-31

### Added
- Lifted real **MLEvolve** (Apache-2.0) MCGS primitives into `src/kaggle_agent/l3_strategy/mcgs.py`: UCT scoring, Beta posterior mean, piecewise exploration decay, branch-diverse Top-K selection, stagnation detection, and cross-branch fusion triggers.
- Lifted real **LoongFlow** (Apache-2.0) PES selection primitives into `src/kaggle_agent/l3_strategy/pes.py`: structural population diversity metric, diversity-driven adaptive temperature control, and numerically stable Boltzmann selection.
- Lifted **MLExpert** Task Factory, **AutoKaggle** 6-phase tabular pipeline, **MLE-STAR** cold-start query builder, and **AutoMLGen** domain priors into `src/kaggle_agent/l3_strategy/factory.py`.
- Added CLI subcommands: `factory`, `mcgs-eval`, `pes-select`, and `sync-specialists` (shallow-clones all 10 upstream specialist repos into `.kaggle-agent/specialists/`).
- Added unit and CLI tests in `tests/test_lifted_engines.py`.

## [0.2.0] - 2026-12-31

### Added
- 10-specialist Meta-Orchestrator registry (`mlevolve`, `mlexpert`, `comind`, `kapso`, `loongflow`, `aibuildai`, `mle_star`, `autokaggle`, `researchforge`, `automlgen`) with shared artifact contracts, license notes, and compute tiers.
- Learned task router (`route`, `specialist-record`) combining modality/flag priors with EMA-updated `router_weights`.
- CoMind-inspired Idea Pool / Report Pool (`idea-add`, `ideas`) backed by SQLite WAL and offline BM25 search.
- ResearchForge keep-or-revert experiment gate and human-in-the-loop submission approval gate (`gate`, `approve`) enforcing daily Kaggle submission quota caps.
- Unified portfolio overview command (`portfolio`) and tests (`tests/test_orchestrator.py`).

## [0.1.0] - 2026-12-31

### Added
- Reverse-engineered workflow from `MSNP1381/kaggle-Agent` into strict L1–L7 layered Python stdlib architecture.
- L4 immutable domain models (`WorkflowState` FSM, `ContextMessage`, `CompactionManifest`, `Episode`, `Lesson`, `StrategyStats`, `AgentConfig`).
- L5 pure policy engine for deterministic TokenGuard budgets and EMA self-improvement promotion/demotion.
- L3 pure strategies: idempotent TokenGuard compaction ladder, offline BM25 retrieval, error categorization & lesson extraction, and adaptive task planner.
- L2 adapters: injectable `Clock`, fail-safe `ResilientTokenizer`, and safe offline CSV profiler.
- L1 persistence: SQLite WAL `MemoryStore`, rolling LRU `SessionLedger`, and redacted hash-chained `AuditLogger`.
- L6 orchestrators: offline `PreflightGuard` (`ALLOW | SHRINK | REJECT`) and `SelfImprovementEngine`.
- L7 thin CLI (`init`, `profile`, `plan`, `check`, `record`, `enhance`, `lessons`, `evolve`, `status`).
- Multi-CLI portable plugin bundle (`plugin/SKILL.md`, Claude Code, Codex, OpenCode, `plugin/install.py`).
- Unit tests and AST layer-boundary enforcement test suite.
