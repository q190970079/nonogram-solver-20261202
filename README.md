# nonogram-solver-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/q190970079/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/q190970079/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A deterministic nonogram (paint-by-numbers) solver in a single dependency-free
TypeScript file, built for make.fun's "Build the best nonogram solver"
bounty. It answers 10 puzzles per run within a fixed work budget.

How it works:

- Exact line analysis by dynamic programming over block placements, with
  memoised forced-cell computation and a propagation queue.
- Belief propagation (sum-product and max-product) over line placements,
  driving decimation whose every committed cell is a backtrackable decision;
  probing rounds add failed-literal and common-consequence forcings.
- Line-based local search: each move re-places one violated line optimally
  against cross-line flip deltas (weighted DP), with dynamic line weights.
- Large-neighbourhood exact finish and guided decimation from the best grid
  found, then DFS with restarts as a fallback.
- Fully deterministic: fixed work budgets only, no wall-clock decisions, so
  two executions write identical bytes.

Run it locally:

```
MAKEFUN_INPUT_DIR=<input> MAKEFUN_OUTPUT_DIR=<output> node main.ts
```

Each instance is read from `$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` and answered
at `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt`.
