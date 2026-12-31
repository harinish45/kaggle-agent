# Third-Party Notices & Attributions

`kaggle-agent` itself is MIT licensed (see `LICENSE`). Certain pure reference primitives in `src/kaggle_agent/l3_strategy/` were independently implemented in zero-dependency Python stdlib based on published algorithmic concepts from the following Apache-2.0 projects:

1. **InternScience/MLEvolve** (Apache-2.0) — https://github.com/InternScience/MLEvolve
   - Concepts adapted in `src/kaggle_agent/l3_strategy/mcgs.py`: UCT scoring with Beta posterior mean, piecewise exploration decay `C`, branch-diverse Top-K selection, stagnation detection, and cross-branch fusion trigger conditions.
2. **baidu-baige/LoongFlow** (Apache-2.0) — https://github.com/baidu-baige/LoongFlow
   - Concepts adapted in `src/kaggle_agent/l3_strategy/pes.py`: structural population diversity score, diversity-driven adaptive temperature blending, and numerically stable Boltzmann probability scaling.

Note: `sync-specialists` clones external repositories into `.kaggle-agent/specialists/` (gitignored, not bundled in this repository). Users must verify each upstream repository's license (including `InternScience/MLExpert`, which had no root `LICENSE` file at review time) before commercial redistribution.
