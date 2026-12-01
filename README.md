# Shrinking code: ten car-yard skills, seven treatments

CSC491 SE for AI (NC State, Fall '26), group U5. Data: MOOT `auto93.csv`
(398 cars; goals: light `Lbs-`, quick `Acc+`, economical `Mpg+`).

**The question:** when an LLM builds ten skills in steps, does reusing earlier
code (and a library) make each step smaller, and does reuse save resources or
just shift the cost somewhere else?

- Customer asks, each tagged with its skill: [docs/requirements.md](docs/requirements.md)
- Skill contracts and how they are scored: [docs/evaluation.md](docs/evaluation.md)
- Prompts for T1–T6: [prompts/treatment_prompts.md](prompts/treatment_prompts.md)

## Setup (once)

```bash
git clone <REPO URL> && cd <REPO>
python3 --version                        # 3.12+ (ezr.py needs it for T5/T6)
pip install scikit-learn numpy scipy     # T3/T4 use scikit-learn + NumPy
```

Nothing else is needed to run the demos or the evaluator. You only need the
Codex CLI to **regenerate** runs (see the end of this file).

## Demos: one command each

Every demo runs one skill from one treatment run on `data/auto93.csv`
(seeded 50/50 train/test split) and prints the answer plus a sanity check.
Swap `treatment6-run1` for any run folder (`treatment1-run1` … `treatment6-run10`, `<T7 FOLDER>`).

| # | Skill | Customer ask | Command |
|---|---|---|---|
| 1 | remember | Which of my cars are the best and worst on the lot? | `python3 experiments/demo.py --dir treatment6-run1 --skill remember` |
| 2 | guess | What mpg will this car get before I test-drive it? | `python3 experiments/demo.py --dir treatment6-run1 --skill guess` |
| 3 | certify | Are American cars really thirstier than Japanese ones, or is that noise? | `python3 experiments/demo.py --dir treatment6-run1 --skill certify` |
| 4 | flow | Cars arrive one at a time: keep or reject each before the next arrives? | `python3 experiments/demo.py --dir treatment6-run1 --skill flow` |
| 5 | blame | Why does this car get such poor mpg? | `python3 experiments/demo.py --dir treatment6-run1 --skill blame` |
| 6 | justify | Should I recommend this car, and why should the buyer believe me? | `python3 experiments/demo.py --dir treatment6-run1 --skill justify` |
| 7 | choose | Find me a great car, but I only have 10 test drives. | `python3 experiments/demo.py --dir treatment6-run1 --skill choose` |
| 8 | fix | What would it take for this car to hit 30 mpg? | `python3 experiments/demo.py --dir treatment6-run1 --skill fix` |
| 9 | spot | Which listings look like typos or fake mpg claims? | `python3 experiments/demo.py --dir treatment6-run1 --skill spot` |
| 10 | race | Is your mpg predictor actually better than the simple one? | `python3 experiments/demo.py --dir treatment6-run1 --skill race` |

All ten at once: `python3 experiments/demo.py --dir treatment6-run1 --all`
A different split: add `--seed 7`. The asks only: `python3 experiments/demo.py --list`

## Reproduce the results: one command each

| What | Command |
|---|---|
| Competency scores for one run | `python3 experiments/run_competency.py --directory treatment6-run1 --trial 1` |
| Time / tokens / cost / LOC tables + `same` tests | `python3 experiments/stats.py` |
| % new code per step (histogram data) | `python3 experiments/stats.py --loc` |
| New code between two steps, from tags | `git diff --stat t6-r1-step2 t6-r1-step3 -- treatment6-run1` |
| List every step tag of a run | `git tag -l 't6-r1-*'` |

Each run's steps are tagged `tX-rN-stepS` (T5/T6 also have `step0`, which
adds `ezr.py` and is not counted as new code). `experiments/run_log.csv` has
one row per step: tokens, seconds, cost, LOC.

## Treatments

| | Library | Reuse earlier steps? |
|---|---|---|
| T1 | none (standard library only) | no |
| T2 | none | yes |
| T3 | scikit-learn + NumPy | no |
| T4 | scikit-learn + NumPy | yes |
| T5 | ezr.py (timm/ezr, commit e2d95ae) | no |
| T6 | ezr.py | yes |
| T7 | written by us, by hand | <yes/no> |

Within each pair the prompts differ only by the reuse sentence; across pairs
only by the library rule. N = 10 runs per treatment for T1–T6.

## Regenerate a run (needs the Codex CLI)

```bash
npm install -g @openai/codex
mkdir -p ~/codex-clean && CODEX_HOME=~/codex-clean codex login
bash scripts/one_run.sh T6 1      # branch, 10 fresh Codex sessions, tags, merge, evaluator
```

Each step is a fresh `codex exec` session in an empty temporary folder
(read-only sandbox, isolated `CODEX_HOME`), so no run can see another.
Earlier files from the same run are pasted into the prompt.

## Layout

```
data/auto93.csv              the data
docs/requirements.md         customer asks, each tagged with a skill
docs/evaluation.md           contracts + scoring
prompts/treatment_prompts.md prompts for T1–T6
scripts/run_codex.py         runs one treatment run, step by step
scripts/one_run.sh           one command per run
experiments/demo.py          the demos above
experiments/stats.py         resource tables + same() tests
experiments/run_competency.py  competency evaluator
experiments/run_log.csv      one row per step
treatmentX-runN/             generated code, one file per skill
lib/ezr.py                   ezr, pasted into T5/T6 prompts
```
