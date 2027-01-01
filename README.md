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

## Meta-Orchestrator: 10-Specialist Portfolio

Rather than merging 10 incompatible codebases into a fragile monolith, `kaggle-agent` orchestrates all ten as **specialist modules** connected through shared artifacts (`data_path`, `eval_script`, `submission_file`), a shared SQLite memory store, and a learned task router:

| ID | Upstream Repo | Specialty | Search / Role |
|---|---|---|---|
| `mlevolve` | [InternScience/MLEvolve](https://github.com/InternScience/MLEvolve) | Progressive MCGS + self-evolving multi-agent | Exploration brain (CV/NLP/Audio) |
| `mlexpert` | [InternScience/MLExpert](https://github.com/InternScience/MLExpert) | 35B MoE long-horizon MLE | Kaggle-MLE Factory & Lite tasks |
| `comind` | [comind-ml/CoMind](https://github.com/comind-ml/CoMind) | Live notebook & discussion mining | Idea Pool / Report Pool |
| `kapso` | [Leeroo-AI/kapso](https://github.com/Leeroo-AI/kapso) | Model-agnostic campaign engine | Experience bank & CLI harness |
| `loongflow` | [baidu-baige/LoongFlow](https://github.com/baidu-baige/LoongFlow) | Plan-Execute-Summary (PES) | Escapes local optima |
| `aibuildai` | [aibuildai/AI-Build-AI](https://github.com/aibuildai/AI-Build-AI) | Autonomous manager-agent orchestration | Full-pipeline decomposition |
| `mle_star` | [google/adk-samples](https://github.com/google/adk-samples) | Web-search + targeted code refinement | Fast cold-start module |
| `autokaggle` | [multimodal-art-projection/AutoKaggle](https://github.com/multimodal-art-projection/AutoKaggle) | 5 cooperating agents for tabular data | 6-phase tabular pipeline |
| `researchforge` | [forger-labs-hq/researchforge](https://github.com/forger-labs-hq/researchforge) | Human-in-the-loop autoresearch | Keep-or-revert & submission gate |
| `automlgen` | [Alpha-Innovator/InternAgent](https://github.com/Alpha-Innovator/InternAgent) | Foundational MCGS + domain KB | Prior-guidance layer |

```bash
# List all 10 specialists (with licenses & compute notes)
kaggle-agent specialists

# Route a competition (rule priors + learned router weights)
kaggle-agent route --competition glass-2026 --modality tabular --live

# Save & retrieve community ideas (CoMind Idea Pool)
kaggle-agent idea-add --competition glass-2026 --source notebook --title "Oxide ratios" --summary "SiO2/Al2O3 boosted CV" --score-hint 0.84
kaggle-agent ideas --query "oxide ratio" --competition glass-2026

# Run ResearchForge keep-or-revert + human-in-the-loop submission gate
kaggle-agent gate --competition glass-2026 --specialist mlevolve --metric-before 0.80 --metric-after 0.85
kaggle-agent approve --gate-id <gt_id> --decision approved

# Update learned router weights after each specialist finishes
kaggle-agent specialist-record --modality tabular --specialist loongflow --outcome improved --tokens-used 2000

# View unified portfolio status
kaggle-agent portfolio

# Generate MLExpert task factory spec + AutoKaggle 6-phase plan + MLE-STAR queries + AutoMLGen priors
kaggle-agent factory --competition glass-2026 --modality tabular --metric accuracy --target Type

# Evaluate MLEvolve MCGS search graph (UCT, decay C, branch-diverse Top-K, fusion trigger)
kaggle-agent mcgs-eval --nodes nodes.json --k 4 --max-per-branch 1

# Run LoongFlow PES Boltzmann parent selection with adaptive temperature
kaggle-agent pes-select --candidates candidates.json --temp 1.0

# Shallow-clone all 10 upstream specialist repos locally (respects upstream licenses)
kaggle-agent sync-specialists --dest .kaggle-agent/specialists

# Verify local installation status of all 10 specialist repos + memory store
kaggle-agent doctor

# Run the unified 10-specialist MasterEngine pipeline under offline TokenGuard
kaggle-agent master --competition glass-2026 --modality tabular --metric accuracy --csv path/to/train.csv --target Type --live

# Validate submission integrity deterministically
kaggle-agent validate-submission --sub submission.csv --test test.csv --id Id --target Type [--prob-bounds]

# Run a local training script with timeout & exit-code error mapping
kaggle-agent run --script train.py --timeout 3600

# Audit chain verification & session token ledger management
kaggle-agent verify-audit
kaggle-agent sessions
kaggle-agent record-usage --session-id default --tokens 1200
kaggle-agent session-reset --session-id default

# APEX-10 orchestration commands (config: apex_config.toml, prompts: apex/prompts/)
kaggle-agent apex-route --domain tabular --metric accuracy --rows 214 --cols 10
kaggle-agent apex-kill-check --elapsed-ratio 0.45
kaggle-agent apex-memorize --input memory_record.json
kaggle-agent apex-meta-eval
```

### `context.json` Schema (`kaggle-agent check`)
```json
{
  "messages": [
    { "id": "sys", "role": "system", "content": "Rules...", "priority": "PINNED", "turn_index": 0, "pinned": true },
    { "id": "u1",  "role": "user",   "content": "Task...",  "priority": "NORMAL", "turn_index": 1, "pinned": false }
  ]
}
```
Default tokenizer is 100% offline (class/script-weighted estimator). Set `KAGGLE_AGENT_TOKENIZER=tiktoken` to opt into `tiktoken` when installed.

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
