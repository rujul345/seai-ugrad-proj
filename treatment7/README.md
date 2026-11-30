# Treatment 7 adapters

T7 is the team's hand-written implementation in `src/`. Its functions were written
before the shared contract in `docs/evaluation.md`, so `run_competency.py` can't call
them directly. These adapters wrap the real `src/` modules in the contract
("with adapters where necessary", `docs/evaluation.md`). T7 logic is not modified.

Run from the repo root, for N = 1..10:

    python experiments/run_competency.py --directory treatment7 --trial N \
      --output experiments/results/treatment7_trialNN.json

T7 is one build, so each trial scores the same code on a different split.

What each adapter does with T7:

- remember, guess, spot: direct calls to T7 functions.
- flow: incoming cars have no MPG, so T7 guess predicts it, then T7
  `failed_requirements` checks it against the MPG threshold.
- choose: test-drives the first `budget` cars in T7's `arrival_order` through
  the oracle, then T7 `choose` picks from those.
- race: T7 race has no model of its own, so T7 guess is raced against the
  supplied baseline.
- certify: T7 `compare_groups` only splits one table by age, so T7's rule
  (mean gap > 0.05) is applied to the two supplied groups.
- blame: T7 ranks build facts for the whole lot ("thirsty"), not one car; the
  evaluator's reference ranks goal columns, so this scores low by design.
- justify: T7 "good buy"/"bad buy" maps to accept/reject; features are the
  requirements T7 says the car fails.
- fix: T7 `fix_changes` edits goal columns (not allowed by the contract), so
  changes = {}; T7 `find_alternative` is used with requirements from target.
