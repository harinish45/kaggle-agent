# kaggle-agent (Codex Instructions)

When solving Kaggle or ML competition tasks in this repository:
1. Run `kaggle-agent init` if `.kaggle-agent/memory.sqlite3` does not exist.
2. Run `kaggle-agent profile --csv <train.csv> --target <col>` before writing EDA or modeling code.
3. Run `kaggle-agent plan --competition <slug> --metric <metric>` to reuse `PROMOTED` strategies and avoid `DEMOTED` ones.
4. Before each coding iteration, run `kaggle-agent enhance --query "<task>" --task-type <type>` to pull top verified lessons and few-shots.
5. After each iteration, run `kaggle-agent record ...` with actual CV metrics, token usage, iterations, and outcome (`improved|succeeded|regressed|failed`).
6. Run `kaggle-agent check --input <messages.json>` before large context dispatches. Never bypass exit code `2` (`REJECT`).
