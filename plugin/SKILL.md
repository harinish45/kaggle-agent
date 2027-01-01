---
name: kaggle-agent
description: Self-improving, TokenGuard-enforced Kaggle ML workflow plugin. Profiles CSV datasets, generates evolving plans from past runs, retrieves BM25 lessons & few-shots, checks token budgets offline (ALLOW | SHRINK | REJECT), and records every iteration outcome to compound efficiency across CLI agents.
---

# kaggle-agent Skill

Use `kaggle-agent` on every Kaggle or tabular ML competition task so the agent **improves every run** and **never wastes context tokens**.

## Core Self-Improving Workflow

1. **Initialize once per repo:**
   ```bash
   kaggle-agent init
   ```
2. **Profile the dataset safely (no arbitrary code execution):**
   ```bash
   kaggle-agent profile --csv path/to/train.csv --target target_col
   ```
3. **Generate a plan biased toward promoted strategies and away from demoted ones:**
   ```bash
   kaggle-agent plan --competition <slug> --metric <metric_name>
   ```
4. **Enhance the current task with top BM25 lessons & verified few-shot episodes:**
   ```bash
   kaggle-agent enhance --query "<current task description>" --task-type <eda|cv_baseline|feature_eng|model_diversity|ensemble_post|verify_submit>
   ```
5. **Pre-flight TokenGuard check before dispatching large prompts:**
   ```bash
   kaggle-agent check --input context.json --model <model_id>
   ```
   - Exit `0`: `ALLOW` or `SHRINK` (inspect `manifest` when `SHRINK`).
   - Exit `2`: `REJECT` (pinned rules exceed budget — never silently strip pinned rules).
6. **Record EVERY iteration outcome (win, regression, or failure) so future runs improve:**
   ```bash
   kaggle-agent record \
     --competition <slug> \
     --task-type <task_type> \
     --strategy <strategy_name> \
     --code-summary "<concise summary of what changed>" \
     --metric-name <metric_name> \
     --direction <maximize|minimize> \
     --metric-before <float> \
     --metric-after <float> \
     --outcome <improved|succeeded|regressed|failed> \
     --tokens-used <int> \
     --iterations <int> \
     --error "<traceback snippet if failed>"
   ```
7. **Inspect strategy evolution:**
   ```bash
   kaggle-agent evolve
   kaggle-agent lessons
   ```
8. **Route across the 10-specialist portfolio & protect submission quota:**
   ```bash
   kaggle-agent specialists
   kaggle-agent route --competition <slug> --modality <tabular|cv|nlp|audio|time_series|multimodal|lite|cold_start> [--live] [--cold-start] [--lite]
   kaggle-agent idea-add --competition <slug> --source notebook --title "<title>" --summary "<insight>"
   kaggle-agent ideas --query "<topic>" --competition <slug>
   kaggle-agent gate --competition <slug> --specialist <id> --metric-before <float> --metric-after <float>
   kaggle-agent approve --gate-id <gt_id> --decision <approved|rejected>
   kaggle-agent specialist-record --modality <...> --specialist <id> --outcome <improved|succeeded|regressed|failed> --tokens-used <int>
   kaggle-agent portfolio
   ```
9. **Execution, validation, audit & session controls (`v0.5.2`):**
   ```bash
   kaggle-agent doctor                                                     # verify 10/10 local specialists
   kaggle-agent master --competition <slug> --modality tabular --metric <m> --csv train.csv --target <col> --live
   kaggle-agent run --script train.py --timeout 3600                       # run with timeout & exit-code mapping
   kaggle-agent validate-submission --sub submission.csv --test test.csv --id <id> --target <target> [--prob-bounds]
   kaggle-agent verify-audit                                               # verify HMAC audit chain
   kaggle-agent sessions                                                   # inspect persisted session usage
   kaggle-agent record-usage --session-id default --tokens <int>           # charge actual post-flight tokens
   kaggle-agent session-reset --session-id default                         # reset usage without deleting memory
   kaggle-agent approve --gate-id <gt_id> --decision approved --confirm-code <code>
   kaggle-agent apex-route --domain tabular --metric <m> --rows <n> --cols <c>
   kaggle-agent apex-kill-check --elapsed-ratio 0.45
   kaggle-agent apex-memorize --input memory_record.json
   kaggle-agent apex-meta-eval
   ```

## Operating Rules

- Never skip recording failures — `reflect` extracts reusable error-prevention rules automatically.
- Prefer `PROMOTED` strategies and avoid `DEMOTED` strategies shown by `plan` / `evolve`.
- Never log raw secrets, API keys, cookies, or full prompt dumps.
- Always validate submission shape, IDs, NaNs, and target distribution before submitting.
