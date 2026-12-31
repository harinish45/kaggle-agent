# Changelog

All notable changes to this project will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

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
