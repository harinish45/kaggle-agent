# Architecture & Reverse-Engineered Comparison

## Upstream Workflow (`MSNP1381/kaggle-Agent`)

```text
START -> scraper -> data_utils -> planner -> enhancer -> code_gen_agent -> (enhancer | END)
                                                            |
                                              generate_code -> execute_code
                                                    ^               |
                                                    +-- reflect_on_error
```

### Observed Upstream Gaps (from source inspection)
1. **Commented-out self-improvement:** `memory_agent.add_example`, `get_few_shots`, `ask_docs`, and `replanner` were disabled in the live graph.
2. **Heavy infrastructure coupling:** MongoDB, Chroma, OpenAI embeddings, Docker Compose, Jupyter/E2B required just to run.
3. **Hardcoded models/paths:** `gpt-4o`, `anthropic.claude-3-5-sonnet-20240620-v1:0`, and `./input/train.csv` inside `DataUtils._load_dataset`.
4. **Silent truncation:** `states/main.py` sliced `result[:300] + "..."` with no token budget, output reserve, or compaction manifest.
5. **State mutation bugs:** `index = -1` mutated in place inside `enhancer`; `get_executed_codes` used `[:-last_task_num:-1]` slice bug.

## Redesigned `kaggle-agent` (L1–L7)

```text
L7 Surface     src/kaggle_agent/l7_surface/cli.py | plugin/ (SKILL.md + manifests)
    |
L6 Guard       src/kaggle_agent/l6_guard/preflight.py, self_improve.py
    |
L5 Policy      src/kaggle_agent/l5_policy/budget.py, evolution.py        (pure, zero I/O)
L4 Model       src/kaggle_agent/l4_model/*.py                            (pure, immutable)
L3 Strategy    src/kaggle_agent/l3_strategy/*.py                         (pure, idempotent)
L2 Adapter     src/kaggle_agent/l2_adapter/clock.py, tokenizer.py, dataset.py
    |
L1 Persistence src/kaggle_agent/l1_persistence/store.py, ledger.py, audit.py
```

## Self-Improvement Feedback Loop

```text
record_episode() -> categorize_error() -> extract_lesson_rule()
        |                                          |
        v                                          v
update_strategy_stats() (EMA eff/1k tok)    upsert_lesson() (Laplace confidence)
        |                                          |
        +------> PROMOTED / CANDIDATE / DEMOTED ---+
                           |
                           v
       build_plan() + retrieve_context() (BM25 + eff boost)
                           |
                           v
       PreflightGuard (ALLOW | SHRINK | REJECT, offline)
```
