# kaggle-agent

Self-improving, **TokenGuard**-enforced Kaggle ML agent engine and portable plugin for CLI coding agents (**Claude Code**, **Codex**, **OpenCode**, **Gemini CLI**, and **Antigravity**).

Built by reverse-engineering [MSNP1381/kaggle-Agent](https://github.com/MSNP1381/kaggle-Agent) and re-architecting it into a zero-dependency, offline-first **L1–L7 layered system** where every run compounds efficiency.

## What Improved Over `MSNP1381/kaggle-Agent`

| Dimension | Upstream (`MSNP1381/kaggle-Agent`) | `kaggle-agent` (this repo) |
|---|---|---|
| **Runtime deps** | MongoDB, Chroma, OpenAI embeddings, Docker, Jupyter/E2B, LangChain/LangGraph | **Zero external deps** (Python 3.11+ stdlib + SQLite WAL) |
| **Self-improvement loop** | `add_example`, `get_few_shots`, `ask_docs`, and `replanner` commented out | **Live loop:** `record -> reflect -> EMA stats -> promote/demote -> BM25 retrieve` |
| **Token safety** | Silent `result[:300] + "..."` slicing; no budget accounting | **Deterministic TokenGuard:** `ALLOW \| SHRINK \| REJECT`, output reserve, `ceil` safety margin, explicit `CompactionManifest`, `SessionLedger` |
| **Model limits** | Hardcoded `gpt-4o`, `claude-3-5-sonnet`, `avalapis.ir` | Config-driven (`kaggle_agent.toml` + `KAGGLE_AGENT_*` env vars) |
| **Dataset profiling** | Hardcoded `./input/train.csv` inside `DataUtils._load_dataset` | Safe stdlib CSV profiler honoring the provided path |
| **Audit & security** | Arbitrary code exec, swallowed exceptions | Redacted hash-chained JSONL audit log, parameterized SQL, explicit FSM, typed errors |
| **Multi-CLI plugin** | Standalone script only | Ready-to-install `plugin/` for Claude Code, Codex, OpenCode, Gemini CLI, Antigravity |
| **Tests & CI** | None | `unittest` suite + AST layer-boundary check + GitHub Actions CI |

## Quick Start

```bash
# Install editable (zero third-party dependencies)
pip install -e .

# Initialize local SQLite memory store + audit log
kaggle-agent init

# Profile a CSV safely
kaggle-agent profile --csv path/to/train.csv --target target_col

# Generate a self-improving plan
kaggle-agent plan --competition glass-2026 --metric accuracy

# Record an iteration outcome (updates EMA efficiency + lessons + promotion/demotion)
kaggle-agent record \
  --competition glass-2026 \
  --task-type feature_eng \
  --strategy ratio_features \
  --code-summary "Added oxide ratios + inside-fold RobustScaler" \
  --metric-name accuracy \
  --direction maximize \
  --metric-before 0.78 \
  --metric-after 0.83 \
  --outcome improved \
  --tokens-used 1800 \
  --iterations 1

# Retrieve best lessons & few-shots for the next task
kaggle-agent enhance --query "oxide ratio scaling features" --task-type feature_eng

# Run TokenGuard pre-flight check offline
kaggle-agent check --input context.json --model claude-sonnet-4

# Inspect promoted/demoted strategies
kaggle-agent evolve
```

## Install as a Plugin for CLI Agents

```bash
# Preview destinations first
python plugin/install.py --target all --dry-run

# Install for a specific agent (claude-code | codex | opencode | gemini-cli | antigravity | all)
python plugin/install.py --target claude-code
python plugin/install.py --target codex
python plugin/install.py --target opencode
python plugin/install.py --target antigravity
```

## CLI Exit Codes

| Exit Code | Meaning |
|---|---|
| `0` | Success (`ALLOW` or `SHRINK` on `check`) |
| `2` | `REJECT` — pinned content or session cap exceeded (never silently dropped) |
| `1` | Input, config, or runtime error |

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
