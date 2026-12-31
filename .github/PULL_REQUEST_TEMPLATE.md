## Summary
<!-- What changed and why? -->

## Layers Touched
- [ ] L1 Persistence (`src/kaggle_agent/l1_persistence`)
- [ ] L2 Adapter (`src/kaggle_agent/l2_adapter`)
- [ ] L3 Strategy (`src/kaggle_agent/l3_strategy`)
- [ ] L4 Model (`src/kaggle_agent/l4_model`)
- [ ] L5 Policy (`src/kaggle_agent/l5_policy`)
- [ ] L6 Guard (`src/kaggle_agent/l6_guard`)
- [ ] L7 Surface / Plugin (`src/kaggle_agent/l7_surface`, `plugin/`)

## TokenGuard & Self-Improvement Checklist
- [ ] No hardcoded model limits added
- [ ] No silent truncation introduced
- [ ] Guard path performs zero network I/O
- [ ] Unit tests & layer-boundary checks pass (`python -m unittest discover -s tests`)
- [ ] No secrets or raw prompt payloads written to logs
