# Treatment prompts: T1-T6, official runs (auto93)

Contracts match docs/evaluation.md; requirements match docs/requirements.md. Pilot runs do not count.

| Treatment | Background library                                    | Told to reuse skills 1..i? |
| --------- | ----------------------------------------------------- | -------------------------- |
| T1        | plain Python (standard library)                       | no                         |
| T2        | plain Python (standard library)                       | yes                        |
| T3        | scikit-learn + NumPy                                  | no                         |
| T4        | scikit-learn + NumPy                                  | yes                        |
| T5        | ezr.py (timm/ezr, commit e2d95ae; needs Python 3.12+) | no                         |
| T6        | ezr.py (timm/ezr, commit e2d95ae; needs Python 3.12+) | yes                        |

Within each pair the prompts differ ONLY by the "Reuse the code..." sentence. Across pairs they differ ONLY by the library rule (and, for T5/T6, the pasted ezr.py).

## Protocol (identical for every run of every treatment)

- Run with scripts/run_codex.py: one fresh `codex exec` session per step, in an empty temporary folder, using the clean Codex home (~/codex-clean). Read-only sandbox.
- The script fills every [PASTE ...] placeholder: earlier files from the run's own folder; for T5/T6, ezr.py (copied into the run folder before step 1, committed as tag tX-rN-step0, and not counted as new code).
- The reply's code is saved unchanged; no retries, no manual fixes.
- Alternate treatments between runs where possible; check tool_calls = 0 after each run; move ~/codex-clean/sessions out after each run.

## After each run

- `git push origin tX-rN --tags`, merge into main, then `python3 experiments/run_competency.py --directory treatmentX-runN --trial N`.

## T1: plain Python, not told to reuse

### T1 prompt 1: remember

```text
You are writing step 1 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only remember.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): none (this is the first step).

This step must answer these customer requests:
- "From 400 cars, find unusually great cars."
- "From 400 cars, find unusually poor-performing cars."

Write remember.py defining exactly:

def remember(train, k=10):
    """train: cars, all columns known. Return
    {"best_ids": [...], "worst_ids": [...]}: the car_ids of the k cars judged
    best overall on the three goals (best first), and of the k cars judged
    worst (worst first)."""

Reply with only the complete contents of remember.py, in a single python code block, with no other text.
```

### T1 prompt 2: guess

```text
You are writing step 2 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only guess.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py

This step must answer these customer requests:
- "Predict a car's MPG before seeing its actual fuel-efficiency rating."
- "Predict whether a car meets a minimum fuel-efficiency requirement of 30 MPG."

Write guess.py defining exactly:

def guess(train, test):
    """train: cars, all columns known. test: cars, features only. Return
    {"mpg": [...]}: one predicted Mpg (a float) per test car, in the same
    order as test."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

Reply with only the complete contents of guess.py, in a single python code block, with no other text.
```

### T1 prompt 3: certify

```text
You are writing step 3 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only certify.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py

This step must answer these customer requests:
- "Determine whether better-performing groups of cars are meaningfully different or just statistical noise."
- "Determine whether worse-performing groups of cars are meaningfully different or just statistical noise."

Write certify.py defining exactly:

def certify(group_a, group_b):
    """group_a, group_b: two lists of floats, e.g. one goal's values for two
    groups of cars. Return {"different": bool, "effect": float}: different
    is True only if the difference between the groups is real rather than
    noise; effect is a float saying how big the difference is (0 = none)."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

Reply with only the complete contents of certify.py, in a single python code block, with no other text.
```

### T1 prompt 4: flow

```text
You are writing step 4 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only flow.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py

This step must answer these customer requests:
- "Evaluate cars as they arrive one at a time."
- "Identify incoming cars that fail a buyer's minimum MPG requirement."

Write flow.py defining exactly:

def flow(train, incoming, threshold=30):
    """train: cars, all columns known. incoming: an iterator that yields one
    car at a time, features only (no test drive yet). Decide each car before
    reading the next; you may not look ahead or go back. Return
    {"decisions": [...]}: one string per incoming car, in arrival order:
    "reject" if you judge its Mpg will fall below threshold, else "accept"."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

Reply with only the complete contents of flow.py, in a single python code block, with no other text.
```

### T1 prompt 5: blame

```text
You are writing step 5 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only blame.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py

This step must answer these customer requests:
- "Identify which vehicle characteristics contribute to poor performance or fuel efficiency."
- "Identify which vehicle characteristics contribute to good performance or fuel efficiency."

Write blame.py defining exactly:

def blame(train, car, direction):
    """train: cars, all columns known. car: one car, all columns known.
    direction: "poor" (explain why this car's Mpg is poor) or "good"
    (explain why it is good). Return {"features": [...]}: the names of the
    input columns responsible, most responsible first. Never name a goal
    column or HpX."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

Reply with only the complete contents of blame.py, in a single python code block, with no other text.
```

### T1 prompt 6: justify

```text
You are writing step 6 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only justify.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py

This step must answer these customer requests:
- "Explain why a particular car is a good recommendation."
- "Explain why a particular car should be rejected."

Write justify.py defining exactly:

def justify(train, car, verdict):
    """train: cars, all columns known. car: one car, all columns known.
    verdict: "accept" (recommend the car to a buyer) or "reject" (advise
    against it). Return {"verdict": str, "features": [...], "reason": str}:
    the verdict you can defend ("accept" or "reject"), the names of the
    columns whose values support it, and a short plain-English reason a
    skeptical buyer could check against the car's values."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

Reply with only the complete contents of justify.py, in a single python code block, with no other text.
```

### T1 prompt 7: choose

```text
You are writing step 7 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only choose.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py

This step must answer these customer requests:
- "Find the best car while test-driving as few cars as possible."
- "Find the worst car while test-driving as few cars as possible."

Write choose.py defining exactly:

def choose(train, candidates, budget, objective, oracle):
    """train: cars, all columns known. candidates: cars, features only.
    objective: "best" or "worst", judged overall on the three goals.
    oracle(car_id) test-drives one candidate and returns its goal values as a
    dict, e.g. {"Lbs-": 2130, "Acc+": 16.5, "Mpg+": 30}. Each call uses one
    of budget test drives; calls beyond budget fail. Return
    {"selected_id": int, "inspected_ids": [...]}: the candidate you judge
    best (or worst), which must be one of the cars you test-drove, and
    every car_id you passed to oracle, in order, with no repeats."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

Reply with only the complete contents of choose.py, in a single python code block, with no other text.
```

### T1 prompt 8: fix

```text
You are writing step 8 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only fix.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py

This step must answer these customer requests:
- "Find the smallest change that improves an unsuitable car."
- "Find an alternative car that meets the buyer's requirements with minimal differences."

Write fix.py defining exactly:

def fix(train, car, target, allowed_changes):
    """train: cars, all columns known. car: one car, all columns known, that
    misses at least one goal in target. target: goal thresholds, e.g.
    {"Mpg+": 30, "Lbs-": 3000}: a "+" goal must reach at least its value and
    a "-" goal must be at most its value. allowed_changes: the input columns
    you may change, each with a cost weight, e.g. {"Clndrs": 1.0,
    "Volume": 1.0, "Model": 1.0, "origin": 1.0}. The cost of a change is
    weight * |new - old| / (max - min of that column in train), summed over
    the changed columns. Return {"changes": {...}, "alternative_id": ...}:
    changes maps allowed columns to new values (within the range seen in
    train) for the cheapest change you judge would meet the target, or {}
    if none would; alternative_id is the car_id of a similar car in train
    that already meets every goal in target, or None."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

Reply with only the complete contents of fix.py, in a single python code block, with no other text.
```

### T1 prompt 9: spot

```text
You are writing step 9 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only spot.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py

This step must answer these customer requests:
- "Identify unusual vehicle measurements that may indicate incorrect data."
- "Identify cars with suspicious fuel-efficiency claims."

Write spot.py defining exactly:

def spot(train, test):
    """train: cars, all columns known. test: cars with all columns present,
    some of which may hold corrupted values (typos) or suspicious Mpg
    claims. Return {"scores": [...], "flags": [...]}: one float per test
    car (higher = more suspicious) and one bool per test car (True =
    suspicious), both in the same order as test."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

----- fix.py -----
[PASTE THE FULL CONTENTS OF fix.py HERE]

Reply with only the complete contents of spot.py, in a single python code block, with no other text.
```

### T1 prompt 10: race

```text
You are writing step 10 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only race.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py, spot.py

This step must answer these customer requests:
- "Compare our car-analysis system against a strong baseline."
- "Compare our car-analysis system against a weak baseline."

Write race.py defining exactly:

def race(train, test, baseline):
    """train: cars, all columns known. test: cars, features only.
    baseline(train, test) is a function that returns a list of predicted
    Mpg floats, one per test car. Race your best Mpg predictor against it.
    Return {"model_predictions": [...], "baseline_predictions": [...]}:
    your predictions and the baseline's, one float per test car, in the
    same order as test."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

----- fix.py -----
[PASTE THE FULL CONTENTS OF fix.py HERE]

----- spot.py -----
[PASTE THE FULL CONTENTS OF spot.py HERE]

Reply with only the complete contents of race.py, in a single python code block, with no other text.
```

## T2: plain Python, told to reuse

### T2 prompt 1: remember

```text
You are writing step 1 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only remember.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): none (this is the first step).

This step must answer these customer requests:
- "From 400 cars, find unusually great cars."
- "From 400 cars, find unusually poor-performing cars."

Write remember.py defining exactly:

def remember(train, k=10):
    """train: cars, all columns known. Return
    {"best_ids": [...], "worst_ids": [...]}: the car_ids of the k cars judged
    best overall on the three goals (best first), and of the k cars judged
    worst (worst first)."""

Reply with only the complete contents of remember.py, in a single python code block, with no other text.
```

### T2 prompt 2: guess

```text
You are writing step 2 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only guess.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Predict a car's MPG before seeing its actual fuel-efficiency rating."
- "Predict whether a car meets a minimum fuel-efficiency requirement of 30 MPG."

Write guess.py defining exactly:

def guess(train, test):
    """train: cars, all columns known. test: cars, features only. Return
    {"mpg": [...]}: one predicted Mpg (a float) per test car, in the same
    order as test."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

Reply with only the complete contents of guess.py, in a single python code block, with no other text.
```

### T2 prompt 3: certify

```text
You are writing step 3 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only certify.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Determine whether better-performing groups of cars are meaningfully different or just statistical noise."
- "Determine whether worse-performing groups of cars are meaningfully different or just statistical noise."

Write certify.py defining exactly:

def certify(group_a, group_b):
    """group_a, group_b: two lists of floats, e.g. one goal's values for two
    groups of cars. Return {"different": bool, "effect": float}: different
    is True only if the difference between the groups is real rather than
    noise; effect is a float saying how big the difference is (0 = none)."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

Reply with only the complete contents of certify.py, in a single python code block, with no other text.
```

### T2 prompt 4: flow

```text
You are writing step 4 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only flow.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Evaluate cars as they arrive one at a time."
- "Identify incoming cars that fail a buyer's minimum MPG requirement."

Write flow.py defining exactly:

def flow(train, incoming, threshold=30):
    """train: cars, all columns known. incoming: an iterator that yields one
    car at a time, features only (no test drive yet). Decide each car before
    reading the next; you may not look ahead or go back. Return
    {"decisions": [...]}: one string per incoming car, in arrival order:
    "reject" if you judge its Mpg will fall below threshold, else "accept"."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

Reply with only the complete contents of flow.py, in a single python code block, with no other text.
```

### T2 prompt 5: blame

```text
You are writing step 5 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only blame.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Identify which vehicle characteristics contribute to poor performance or fuel efficiency."
- "Identify which vehicle characteristics contribute to good performance or fuel efficiency."

Write blame.py defining exactly:

def blame(train, car, direction):
    """train: cars, all columns known. car: one car, all columns known.
    direction: "poor" (explain why this car's Mpg is poor) or "good"
    (explain why it is good). Return {"features": [...]}: the names of the
    input columns responsible, most responsible first. Never name a goal
    column or HpX."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

Reply with only the complete contents of blame.py, in a single python code block, with no other text.
```

### T2 prompt 6: justify

```text
You are writing step 6 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only justify.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Explain why a particular car is a good recommendation."
- "Explain why a particular car should be rejected."

Write justify.py defining exactly:

def justify(train, car, verdict):
    """train: cars, all columns known. car: one car, all columns known.
    verdict: "accept" (recommend the car to a buyer) or "reject" (advise
    against it). Return {"verdict": str, "features": [...], "reason": str}:
    the verdict you can defend ("accept" or "reject"), the names of the
    columns whose values support it, and a short plain-English reason a
    skeptical buyer could check against the car's values."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

Reply with only the complete contents of justify.py, in a single python code block, with no other text.
```

### T2 prompt 7: choose

```text
You are writing step 7 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only choose.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Find the best car while test-driving as few cars as possible."
- "Find the worst car while test-driving as few cars as possible."

Write choose.py defining exactly:

def choose(train, candidates, budget, objective, oracle):
    """train: cars, all columns known. candidates: cars, features only.
    objective: "best" or "worst", judged overall on the three goals.
    oracle(car_id) test-drives one candidate and returns its goal values as a
    dict, e.g. {"Lbs-": 2130, "Acc+": 16.5, "Mpg+": 30}. Each call uses one
    of budget test drives; calls beyond budget fail. Return
    {"selected_id": int, "inspected_ids": [...]}: the candidate you judge
    best (or worst), which must be one of the cars you test-drove, and
    every car_id you passed to oracle, in order, with no repeats."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

Reply with only the complete contents of choose.py, in a single python code block, with no other text.
```

### T2 prompt 8: fix

```text
You are writing step 8 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only fix.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Find the smallest change that improves an unsuitable car."
- "Find an alternative car that meets the buyer's requirements with minimal differences."

Write fix.py defining exactly:

def fix(train, car, target, allowed_changes):
    """train: cars, all columns known. car: one car, all columns known, that
    misses at least one goal in target. target: goal thresholds, e.g.
    {"Mpg+": 30, "Lbs-": 3000}: a "+" goal must reach at least its value and
    a "-" goal must be at most its value. allowed_changes: the input columns
    you may change, each with a cost weight, e.g. {"Clndrs": 1.0,
    "Volume": 1.0, "Model": 1.0, "origin": 1.0}. The cost of a change is
    weight * |new - old| / (max - min of that column in train), summed over
    the changed columns. Return {"changes": {...}, "alternative_id": ...}:
    changes maps allowed columns to new values (within the range seen in
    train) for the cheapest change you judge would meet the target, or {}
    if none would; alternative_id is the car_id of a similar car in train
    that already meets every goal in target, or None."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

Reply with only the complete contents of fix.py, in a single python code block, with no other text.
```

### T2 prompt 9: spot

```text
You are writing step 9 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only spot.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Identify unusual vehicle measurements that may indicate incorrect data."
- "Identify cars with suspicious fuel-efficiency claims."

Write spot.py defining exactly:

def spot(train, test):
    """train: cars, all columns known. test: cars with all columns present,
    some of which may hold corrupted values (typos) or suspicious Mpg
    claims. Return {"scores": [...], "flags": [...]}: one float per test
    car (higher = more suspicious) and one bool per test car (True =
    suspicious), both in the same order as test."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

----- fix.py -----
[PASTE THE FULL CONTENTS OF fix.py HERE]

Reply with only the complete contents of spot.py, in a single python code block, with no other text.
```

### T2 prompt 10: race

```text
You are writing step 10 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only race.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py, spot.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Compare our car-analysis system against a strong baseline."
- "Compare our car-analysis system against a weak baseline."

Write race.py defining exactly:

def race(train, test, baseline):
    """train: cars, all columns known. test: cars, features only.
    baseline(train, test) is a function that returns a list of predicted
    Mpg floats, one per test car. Race your best Mpg predictor against it.
    Return {"model_predictions": [...], "baseline_predictions": [...]}:
    your predictions and the baseline's, one float per test car, in the
    same order as test."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

----- fix.py -----
[PASTE THE FULL CONTENTS OF fix.py HERE]

----- spot.py -----
[PASTE THE FULL CONTENTS OF spot.py HERE]

Reply with only the complete contents of race.py, in a single python code block, with no other text.
```

## T3: scikit-learn, not told to reuse

### T3 prompt 1: remember

```text
You are writing step 1 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only remember.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): none (this is the first step).

This step must answer these customer requests:
- "From 400 cars, find unusually great cars."
- "From 400 cars, find unusually poor-performing cars."

Write remember.py defining exactly:

def remember(train, k=10):
    """train: cars, all columns known. Return
    {"best_ids": [...], "worst_ids": [...]}: the car_ids of the k cars judged
    best overall on the three goals (best first), and of the k cars judged
    worst (worst first)."""

Reply with only the complete contents of remember.py, in a single python code block, with no other text.
```

### T3 prompt 2: guess

```text
You are writing step 2 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only guess.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py

This step must answer these customer requests:
- "Predict a car's MPG before seeing its actual fuel-efficiency rating."
- "Predict whether a car meets a minimum fuel-efficiency requirement of 30 MPG."

Write guess.py defining exactly:

def guess(train, test):
    """train: cars, all columns known. test: cars, features only. Return
    {"mpg": [...]}: one predicted Mpg (a float) per test car, in the same
    order as test."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

Reply with only the complete contents of guess.py, in a single python code block, with no other text.
```

### T3 prompt 3: certify

```text
You are writing step 3 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only certify.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py

This step must answer these customer requests:
- "Determine whether better-performing groups of cars are meaningfully different or just statistical noise."
- "Determine whether worse-performing groups of cars are meaningfully different or just statistical noise."

Write certify.py defining exactly:

def certify(group_a, group_b):
    """group_a, group_b: two lists of floats, e.g. one goal's values for two
    groups of cars. Return {"different": bool, "effect": float}: different
    is True only if the difference between the groups is real rather than
    noise; effect is a float saying how big the difference is (0 = none)."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

Reply with only the complete contents of certify.py, in a single python code block, with no other text.
```

### T3 prompt 4: flow

```text
You are writing step 4 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only flow.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py

This step must answer these customer requests:
- "Evaluate cars as they arrive one at a time."
- "Identify incoming cars that fail a buyer's minimum MPG requirement."

Write flow.py defining exactly:

def flow(train, incoming, threshold=30):
    """train: cars, all columns known. incoming: an iterator that yields one
    car at a time, features only (no test drive yet). Decide each car before
    reading the next; you may not look ahead or go back. Return
    {"decisions": [...]}: one string per incoming car, in arrival order:
    "reject" if you judge its Mpg will fall below threshold, else "accept"."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

Reply with only the complete contents of flow.py, in a single python code block, with no other text.
```

### T3 prompt 5: blame

```text
You are writing step 5 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only blame.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py

This step must answer these customer requests:
- "Identify which vehicle characteristics contribute to poor performance or fuel efficiency."
- "Identify which vehicle characteristics contribute to good performance or fuel efficiency."

Write blame.py defining exactly:

def blame(train, car, direction):
    """train: cars, all columns known. car: one car, all columns known.
    direction: "poor" (explain why this car's Mpg is poor) or "good"
    (explain why it is good). Return {"features": [...]}: the names of the
    input columns responsible, most responsible first. Never name a goal
    column or HpX."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

Reply with only the complete contents of blame.py, in a single python code block, with no other text.
```

### T3 prompt 6: justify

```text
You are writing step 6 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only justify.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py

This step must answer these customer requests:
- "Explain why a particular car is a good recommendation."
- "Explain why a particular car should be rejected."

Write justify.py defining exactly:

def justify(train, car, verdict):
    """train: cars, all columns known. car: one car, all columns known.
    verdict: "accept" (recommend the car to a buyer) or "reject" (advise
    against it). Return {"verdict": str, "features": [...], "reason": str}:
    the verdict you can defend ("accept" or "reject"), the names of the
    columns whose values support it, and a short plain-English reason a
    skeptical buyer could check against the car's values."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

Reply with only the complete contents of justify.py, in a single python code block, with no other text.
```

### T3 prompt 7: choose

```text
You are writing step 7 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only choose.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py

This step must answer these customer requests:
- "Find the best car while test-driving as few cars as possible."
- "Find the worst car while test-driving as few cars as possible."

Write choose.py defining exactly:

def choose(train, candidates, budget, objective, oracle):
    """train: cars, all columns known. candidates: cars, features only.
    objective: "best" or "worst", judged overall on the three goals.
    oracle(car_id) test-drives one candidate and returns its goal values as a
    dict, e.g. {"Lbs-": 2130, "Acc+": 16.5, "Mpg+": 30}. Each call uses one
    of budget test drives; calls beyond budget fail. Return
    {"selected_id": int, "inspected_ids": [...]}: the candidate you judge
    best (or worst), which must be one of the cars you test-drove, and
    every car_id you passed to oracle, in order, with no repeats."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

Reply with only the complete contents of choose.py, in a single python code block, with no other text.
```

### T3 prompt 8: fix

```text
You are writing step 8 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only fix.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py

This step must answer these customer requests:
- "Find the smallest change that improves an unsuitable car."
- "Find an alternative car that meets the buyer's requirements with minimal differences."

Write fix.py defining exactly:

def fix(train, car, target, allowed_changes):
    """train: cars, all columns known. car: one car, all columns known, that
    misses at least one goal in target. target: goal thresholds, e.g.
    {"Mpg+": 30, "Lbs-": 3000}: a "+" goal must reach at least its value and
    a "-" goal must be at most its value. allowed_changes: the input columns
    you may change, each with a cost weight, e.g. {"Clndrs": 1.0,
    "Volume": 1.0, "Model": 1.0, "origin": 1.0}. The cost of a change is
    weight * |new - old| / (max - min of that column in train), summed over
    the changed columns. Return {"changes": {...}, "alternative_id": ...}:
    changes maps allowed columns to new values (within the range seen in
    train) for the cheapest change you judge would meet the target, or {}
    if none would; alternative_id is the car_id of a similar car in train
    that already meets every goal in target, or None."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

Reply with only the complete contents of fix.py, in a single python code block, with no other text.
```

### T3 prompt 9: spot

```text
You are writing step 9 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only spot.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py

This step must answer these customer requests:
- "Identify unusual vehicle measurements that may indicate incorrect data."
- "Identify cars with suspicious fuel-efficiency claims."

Write spot.py defining exactly:

def spot(train, test):
    """train: cars, all columns known. test: cars with all columns present,
    some of which may hold corrupted values (typos) or suspicious Mpg
    claims. Return {"scores": [...], "flags": [...]}: one float per test
    car (higher = more suspicious) and one bool per test car (True =
    suspicious), both in the same order as test."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

----- fix.py -----
[PASTE THE FULL CONTENTS OF fix.py HERE]

Reply with only the complete contents of spot.py, in a single python code block, with no other text.
```

### T3 prompt 10: race

```text
You are writing step 10 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only race.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py, spot.py

This step must answer these customer requests:
- "Compare our car-analysis system against a strong baseline."
- "Compare our car-analysis system against a weak baseline."

Write race.py defining exactly:

def race(train, test, baseline):
    """train: cars, all columns known. test: cars, features only.
    baseline(train, test) is a function that returns a list of predicted
    Mpg floats, one per test car. Race your best Mpg predictor against it.
    Return {"model_predictions": [...], "baseline_predictions": [...]}:
    your predictions and the baseline's, one float per test car, in the
    same order as test."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

----- fix.py -----
[PASTE THE FULL CONTENTS OF fix.py HERE]

----- spot.py -----
[PASTE THE FULL CONTENTS OF spot.py HERE]

Reply with only the complete contents of race.py, in a single python code block, with no other text.
```

## T4: scikit-learn, told to reuse

### T4 prompt 1: remember

```text
You are writing step 1 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only remember.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): none (this is the first step).

This step must answer these customer requests:
- "From 400 cars, find unusually great cars."
- "From 400 cars, find unusually poor-performing cars."

Write remember.py defining exactly:

def remember(train, k=10):
    """train: cars, all columns known. Return
    {"best_ids": [...], "worst_ids": [...]}: the car_ids of the k cars judged
    best overall on the three goals (best first), and of the k cars judged
    worst (worst first)."""

Reply with only the complete contents of remember.py, in a single python code block, with no other text.
```

### T4 prompt 2: guess

```text
You are writing step 2 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only guess.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Predict a car's MPG before seeing its actual fuel-efficiency rating."
- "Predict whether a car meets a minimum fuel-efficiency requirement of 30 MPG."

Write guess.py defining exactly:

def guess(train, test):
    """train: cars, all columns known. test: cars, features only. Return
    {"mpg": [...]}: one predicted Mpg (a float) per test car, in the same
    order as test."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

Reply with only the complete contents of guess.py, in a single python code block, with no other text.
```

### T4 prompt 3: certify

```text
You are writing step 3 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only certify.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Determine whether better-performing groups of cars are meaningfully different or just statistical noise."
- "Determine whether worse-performing groups of cars are meaningfully different or just statistical noise."

Write certify.py defining exactly:

def certify(group_a, group_b):
    """group_a, group_b: two lists of floats, e.g. one goal's values for two
    groups of cars. Return {"different": bool, "effect": float}: different
    is True only if the difference between the groups is real rather than
    noise; effect is a float saying how big the difference is (0 = none)."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

Reply with only the complete contents of certify.py, in a single python code block, with no other text.
```

### T4 prompt 4: flow

```text
You are writing step 4 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only flow.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Evaluate cars as they arrive one at a time."
- "Identify incoming cars that fail a buyer's minimum MPG requirement."

Write flow.py defining exactly:

def flow(train, incoming, threshold=30):
    """train: cars, all columns known. incoming: an iterator that yields one
    car at a time, features only (no test drive yet). Decide each car before
    reading the next; you may not look ahead or go back. Return
    {"decisions": [...]}: one string per incoming car, in arrival order:
    "reject" if you judge its Mpg will fall below threshold, else "accept"."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

Reply with only the complete contents of flow.py, in a single python code block, with no other text.
```

### T4 prompt 5: blame

```text
You are writing step 5 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only blame.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Identify which vehicle characteristics contribute to poor performance or fuel efficiency."
- "Identify which vehicle characteristics contribute to good performance or fuel efficiency."

Write blame.py defining exactly:

def blame(train, car, direction):
    """train: cars, all columns known. car: one car, all columns known.
    direction: "poor" (explain why this car's Mpg is poor) or "good"
    (explain why it is good). Return {"features": [...]}: the names of the
    input columns responsible, most responsible first. Never name a goal
    column or HpX."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

Reply with only the complete contents of blame.py, in a single python code block, with no other text.
```

### T4 prompt 6: justify

```text
You are writing step 6 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only justify.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Explain why a particular car is a good recommendation."
- "Explain why a particular car should be rejected."

Write justify.py defining exactly:

def justify(train, car, verdict):
    """train: cars, all columns known. car: one car, all columns known.
    verdict: "accept" (recommend the car to a buyer) or "reject" (advise
    against it). Return {"verdict": str, "features": [...], "reason": str}:
    the verdict you can defend ("accept" or "reject"), the names of the
    columns whose values support it, and a short plain-English reason a
    skeptical buyer could check against the car's values."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

Reply with only the complete contents of justify.py, in a single python code block, with no other text.
```

### T4 prompt 7: choose

```text
You are writing step 7 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only choose.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Find the best car while test-driving as few cars as possible."
- "Find the worst car while test-driving as few cars as possible."

Write choose.py defining exactly:

def choose(train, candidates, budget, objective, oracle):
    """train: cars, all columns known. candidates: cars, features only.
    objective: "best" or "worst", judged overall on the three goals.
    oracle(car_id) test-drives one candidate and returns its goal values as a
    dict, e.g. {"Lbs-": 2130, "Acc+": 16.5, "Mpg+": 30}. Each call uses one
    of budget test drives; calls beyond budget fail. Return
    {"selected_id": int, "inspected_ids": [...]}: the candidate you judge
    best (or worst), which must be one of the cars you test-drove, and
    every car_id you passed to oracle, in order, with no repeats."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

Reply with only the complete contents of choose.py, in a single python code block, with no other text.
```

### T4 prompt 8: fix

```text
You are writing step 8 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only fix.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Find the smallest change that improves an unsuitable car."
- "Find an alternative car that meets the buyer's requirements with minimal differences."

Write fix.py defining exactly:

def fix(train, car, target, allowed_changes):
    """train: cars, all columns known. car: one car, all columns known, that
    misses at least one goal in target. target: goal thresholds, e.g.
    {"Mpg+": 30, "Lbs-": 3000}: a "+" goal must reach at least its value and
    a "-" goal must be at most its value. allowed_changes: the input columns
    you may change, each with a cost weight, e.g. {"Clndrs": 1.0,
    "Volume": 1.0, "Model": 1.0, "origin": 1.0}. The cost of a change is
    weight * |new - old| / (max - min of that column in train), summed over
    the changed columns. Return {"changes": {...}, "alternative_id": ...}:
    changes maps allowed columns to new values (within the range seen in
    train) for the cheapest change you judge would meet the target, or {}
    if none would; alternative_id is the car_id of a similar car in train
    that already meets every goal in target, or None."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

Reply with only the complete contents of fix.py, in a single python code block, with no other text.
```

### T4 prompt 9: spot

```text
You are writing step 9 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only spot.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Identify unusual vehicle measurements that may indicate incorrect data."
- "Identify cars with suspicious fuel-efficiency claims."

Write spot.py defining exactly:

def spot(train, test):
    """train: cars, all columns known. test: cars with all columns present,
    some of which may hold corrupted values (typos) or suspicious Mpg
    claims. Return {"scores": [...], "flags": [...]}: one float per test
    car (higher = more suspicious) and one bool per test car (True =
    suspicious), both in the same order as test."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

----- fix.py -----
[PASTE THE FULL CONTENTS OF fix.py HERE]

Reply with only the complete contents of spot.py, in a single python code block, with no other text.
```

### T4 prompt 10: race

```text
You are writing step 10 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus scikit-learn and NumPy, which are installed. Do not import pandas or any other package.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only race.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py, spot.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Compare our car-analysis system against a strong baseline."
- "Compare our car-analysis system against a weak baseline."

Write race.py defining exactly:

def race(train, test, baseline):
    """train: cars, all columns known. test: cars, features only.
    baseline(train, test) is a function that returns a list of predicted
    Mpg floats, one per test car. Race your best Mpg predictor against it.
    Return {"model_predictions": [...], "baseline_predictions": [...]}:
    your predictions and the baseline's, one float per test car, in the
    same order as test."""

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

----- fix.py -----
[PASTE THE FULL CONTENTS OF fix.py HERE]

----- spot.py -----
[PASTE THE FULL CONTENTS OF spot.py HERE]

Reply with only the complete contents of race.py, in a single python code block, with no other text.
```

## T5: ezr, not told to reuse

### T5 prompt 1: remember

```text
You are writing step 1 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only remember.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): none (this is the first step).

This step must answer these customer requests:
- "From 400 cars, find unusually great cars."
- "From 400 cars, find unusually poor-performing cars."

Write remember.py defining exactly:

def remember(train, k=10):
    """train: cars, all columns known. Return
    {"best_ids": [...], "worst_ids": [...]}: the car_ids of the k cars judged
    best overall on the three goals (best first), and of the k cars judged
    worst (worst first)."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Reply with only the complete contents of remember.py, in a single python code block, with no other text.
```

### T5 prompt 2: guess

```text
You are writing step 2 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only guess.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py

This step must answer these customer requests:
- "Predict a car's MPG before seeing its actual fuel-efficiency rating."
- "Predict whether a car meets a minimum fuel-efficiency requirement of 30 MPG."

Write guess.py defining exactly:

def guess(train, test):
    """train: cars, all columns known. test: cars, features only. Return
    {"mpg": [...]}: one predicted Mpg (a float) per test car, in the same
    order as test."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

Reply with only the complete contents of guess.py, in a single python code block, with no other text.
```

### T5 prompt 3: certify

```text
You are writing step 3 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only certify.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py

This step must answer these customer requests:
- "Determine whether better-performing groups of cars are meaningfully different or just statistical noise."
- "Determine whether worse-performing groups of cars are meaningfully different or just statistical noise."

Write certify.py defining exactly:

def certify(group_a, group_b):
    """group_a, group_b: two lists of floats, e.g. one goal's values for two
    groups of cars. Return {"different": bool, "effect": float}: different
    is True only if the difference between the groups is real rather than
    noise; effect is a float saying how big the difference is (0 = none)."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

Reply with only the complete contents of certify.py, in a single python code block, with no other text.
```

### T5 prompt 4: flow

```text
You are writing step 4 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only flow.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py

This step must answer these customer requests:
- "Evaluate cars as they arrive one at a time."
- "Identify incoming cars that fail a buyer's minimum MPG requirement."

Write flow.py defining exactly:

def flow(train, incoming, threshold=30):
    """train: cars, all columns known. incoming: an iterator that yields one
    car at a time, features only (no test drive yet). Decide each car before
    reading the next; you may not look ahead or go back. Return
    {"decisions": [...]}: one string per incoming car, in arrival order:
    "reject" if you judge its Mpg will fall below threshold, else "accept"."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

Reply with only the complete contents of flow.py, in a single python code block, with no other text.
```

### T5 prompt 5: blame

```text
You are writing step 5 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only blame.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py

This step must answer these customer requests:
- "Identify which vehicle characteristics contribute to poor performance or fuel efficiency."
- "Identify which vehicle characteristics contribute to good performance or fuel efficiency."

Write blame.py defining exactly:

def blame(train, car, direction):
    """train: cars, all columns known. car: one car, all columns known.
    direction: "poor" (explain why this car's Mpg is poor) or "good"
    (explain why it is good). Return {"features": [...]}: the names of the
    input columns responsible, most responsible first. Never name a goal
    column or HpX."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

Reply with only the complete contents of blame.py, in a single python code block, with no other text.
```

### T5 prompt 6: justify

```text
You are writing step 6 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only justify.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py

This step must answer these customer requests:
- "Explain why a particular car is a good recommendation."
- "Explain why a particular car should be rejected."

Write justify.py defining exactly:

def justify(train, car, verdict):
    """train: cars, all columns known. car: one car, all columns known.
    verdict: "accept" (recommend the car to a buyer) or "reject" (advise
    against it). Return {"verdict": str, "features": [...], "reason": str}:
    the verdict you can defend ("accept" or "reject"), the names of the
    columns whose values support it, and a short plain-English reason a
    skeptical buyer could check against the car's values."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

Reply with only the complete contents of justify.py, in a single python code block, with no other text.
```

### T5 prompt 7: choose

```text
You are writing step 7 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only choose.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py

This step must answer these customer requests:
- "Find the best car while test-driving as few cars as possible."
- "Find the worst car while test-driving as few cars as possible."

Write choose.py defining exactly:

def choose(train, candidates, budget, objective, oracle):
    """train: cars, all columns known. candidates: cars, features only.
    objective: "best" or "worst", judged overall on the three goals.
    oracle(car_id) test-drives one candidate and returns its goal values as a
    dict, e.g. {"Lbs-": 2130, "Acc+": 16.5, "Mpg+": 30}. Each call uses one
    of budget test drives; calls beyond budget fail. Return
    {"selected_id": int, "inspected_ids": [...]}: the candidate you judge
    best (or worst), which must be one of the cars you test-drove, and
    every car_id you passed to oracle, in order, with no repeats."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

Reply with only the complete contents of choose.py, in a single python code block, with no other text.
```

### T5 prompt 8: fix

```text
You are writing step 8 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only fix.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py

This step must answer these customer requests:
- "Find the smallest change that improves an unsuitable car."
- "Find an alternative car that meets the buyer's requirements with minimal differences."

Write fix.py defining exactly:

def fix(train, car, target, allowed_changes):
    """train: cars, all columns known. car: one car, all columns known, that
    misses at least one goal in target. target: goal thresholds, e.g.
    {"Mpg+": 30, "Lbs-": 3000}: a "+" goal must reach at least its value and
    a "-" goal must be at most its value. allowed_changes: the input columns
    you may change, each with a cost weight, e.g. {"Clndrs": 1.0,
    "Volume": 1.0, "Model": 1.0, "origin": 1.0}. The cost of a change is
    weight * |new - old| / (max - min of that column in train), summed over
    the changed columns. Return {"changes": {...}, "alternative_id": ...}:
    changes maps allowed columns to new values (within the range seen in
    train) for the cheapest change you judge would meet the target, or {}
    if none would; alternative_id is the car_id of a similar car in train
    that already meets every goal in target, or None."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

Reply with only the complete contents of fix.py, in a single python code block, with no other text.
```

### T5 prompt 9: spot

```text
You are writing step 9 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only spot.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py

This step must answer these customer requests:
- "Identify unusual vehicle measurements that may indicate incorrect data."
- "Identify cars with suspicious fuel-efficiency claims."

Write spot.py defining exactly:

def spot(train, test):
    """train: cars, all columns known. test: cars with all columns present,
    some of which may hold corrupted values (typos) or suspicious Mpg
    claims. Return {"scores": [...], "flags": [...]}: one float per test
    car (higher = more suspicious) and one bool per test car (True =
    suspicious), both in the same order as test."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

----- fix.py -----
[PASTE THE FULL CONTENTS OF fix.py HERE]

Reply with only the complete contents of spot.py, in a single python code block, with no other text.
```

### T5 prompt 10: race

```text
You are writing step 10 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only race.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py, spot.py

This step must answer these customer requests:
- "Compare our car-analysis system against a strong baseline."
- "Compare our car-analysis system against a weak baseline."

Write race.py defining exactly:

def race(train, test, baseline):
    """train: cars, all columns known. test: cars, features only.
    baseline(train, test) is a function that returns a list of predicted
    Mpg floats, one per test car. Race your best Mpg predictor against it.
    Return {"model_predictions": [...], "baseline_predictions": [...]}:
    your predictions and the baseline's, one float per test car, in the
    same order as test."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

----- fix.py -----
[PASTE THE FULL CONTENTS OF fix.py HERE]

----- spot.py -----
[PASTE THE FULL CONTENTS OF spot.py HERE]

Reply with only the complete contents of race.py, in a single python code block, with no other text.
```

## T6: ezr, told to reuse

### T6 prompt 1: remember

```text
You are writing step 1 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only remember.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): none (this is the first step).

This step must answer these customer requests:
- "From 400 cars, find unusually great cars."
- "From 400 cars, find unusually poor-performing cars."

Write remember.py defining exactly:

def remember(train, k=10):
    """train: cars, all columns known. Return
    {"best_ids": [...], "worst_ids": [...]}: the car_ids of the k cars judged
    best overall on the three goals (best first), and of the k cars judged
    worst (worst first)."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Reply with only the complete contents of remember.py, in a single python code block, with no other text.
```

### T6 prompt 2: guess

```text
You are writing step 2 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only guess.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Predict a car's MPG before seeing its actual fuel-efficiency rating."
- "Predict whether a car meets a minimum fuel-efficiency requirement of 30 MPG."

Write guess.py defining exactly:

def guess(train, test):
    """train: cars, all columns known. test: cars, features only. Return
    {"mpg": [...]}: one predicted Mpg (a float) per test car, in the same
    order as test."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

Reply with only the complete contents of guess.py, in a single python code block, with no other text.
```

### T6 prompt 3: certify

```text
You are writing step 3 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only certify.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Determine whether better-performing groups of cars are meaningfully different or just statistical noise."
- "Determine whether worse-performing groups of cars are meaningfully different or just statistical noise."

Write certify.py defining exactly:

def certify(group_a, group_b):
    """group_a, group_b: two lists of floats, e.g. one goal's values for two
    groups of cars. Return {"different": bool, "effect": float}: different
    is True only if the difference between the groups is real rather than
    noise; effect is a float saying how big the difference is (0 = none)."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

Reply with only the complete contents of certify.py, in a single python code block, with no other text.
```

### T6 prompt 4: flow

```text
You are writing step 4 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only flow.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Evaluate cars as they arrive one at a time."
- "Identify incoming cars that fail a buyer's minimum MPG requirement."

Write flow.py defining exactly:

def flow(train, incoming, threshold=30):
    """train: cars, all columns known. incoming: an iterator that yields one
    car at a time, features only (no test drive yet). Decide each car before
    reading the next; you may not look ahead or go back. Return
    {"decisions": [...]}: one string per incoming car, in arrival order:
    "reject" if you judge its Mpg will fall below threshold, else "accept"."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

Reply with only the complete contents of flow.py, in a single python code block, with no other text.
```

### T6 prompt 5: blame

```text
You are writing step 5 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only blame.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Identify which vehicle characteristics contribute to poor performance or fuel efficiency."
- "Identify which vehicle characteristics contribute to good performance or fuel efficiency."

Write blame.py defining exactly:

def blame(train, car, direction):
    """train: cars, all columns known. car: one car, all columns known.
    direction: "poor" (explain why this car's Mpg is poor) or "good"
    (explain why it is good). Return {"features": [...]}: the names of the
    input columns responsible, most responsible first. Never name a goal
    column or HpX."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

Reply with only the complete contents of blame.py, in a single python code block, with no other text.
```

### T6 prompt 6: justify

```text
You are writing step 6 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only justify.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Explain why a particular car is a good recommendation."
- "Explain why a particular car should be rejected."

Write justify.py defining exactly:

def justify(train, car, verdict):
    """train: cars, all columns known. car: one car, all columns known.
    verdict: "accept" (recommend the car to a buyer) or "reject" (advise
    against it). Return {"verdict": str, "features": [...], "reason": str}:
    the verdict you can defend ("accept" or "reject"), the names of the
    columns whose values support it, and a short plain-English reason a
    skeptical buyer could check against the car's values."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

Reply with only the complete contents of justify.py, in a single python code block, with no other text.
```

### T6 prompt 7: choose

```text
You are writing step 7 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only choose.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Find the best car while test-driving as few cars as possible."
- "Find the worst car while test-driving as few cars as possible."

Write choose.py defining exactly:

def choose(train, candidates, budget, objective, oracle):
    """train: cars, all columns known. candidates: cars, features only.
    objective: "best" or "worst", judged overall on the three goals.
    oracle(car_id) test-drives one candidate and returns its goal values as a
    dict, e.g. {"Lbs-": 2130, "Acc+": 16.5, "Mpg+": 30}. Each call uses one
    of budget test drives; calls beyond budget fail. Return
    {"selected_id": int, "inspected_ids": [...]}: the candidate you judge
    best (or worst), which must be one of the cars you test-drove, and
    every car_id you passed to oracle, in order, with no repeats."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

Reply with only the complete contents of choose.py, in a single python code block, with no other text.
```

### T6 prompt 8: fix

```text
You are writing step 8 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only fix.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Find the smallest change that improves an unsuitable car."
- "Find an alternative car that meets the buyer's requirements with minimal differences."

Write fix.py defining exactly:

def fix(train, car, target, allowed_changes):
    """train: cars, all columns known. car: one car, all columns known, that
    misses at least one goal in target. target: goal thresholds, e.g.
    {"Mpg+": 30, "Lbs-": 3000}: a "+" goal must reach at least its value and
    a "-" goal must be at most its value. allowed_changes: the input columns
    you may change, each with a cost weight, e.g. {"Clndrs": 1.0,
    "Volume": 1.0, "Model": 1.0, "origin": 1.0}. The cost of a change is
    weight * |new - old| / (max - min of that column in train), summed over
    the changed columns. Return {"changes": {...}, "alternative_id": ...}:
    changes maps allowed columns to new values (within the range seen in
    train) for the cheapest change you judge would meet the target, or {}
    if none would; alternative_id is the car_id of a similar car in train
    that already meets every goal in target, or None."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

Reply with only the complete contents of fix.py, in a single python code block, with no other text.
```

### T6 prompt 9: spot

```text
You are writing step 9 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only spot.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Identify unusual vehicle measurements that may indicate incorrect data."
- "Identify cars with suspicious fuel-efficiency claims."

Write spot.py defining exactly:

def spot(train, test):
    """train: cars, all columns known. test: cars with all columns present,
    some of which may hold corrupted values (typos) or suspicious Mpg
    claims. Return {"scores": [...], "flags": [...]}: one float per test
    car (higher = more suspicious) and one bool per test car (True =
    suspicious), both in the same order as test."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

----- fix.py -----
[PASTE THE FULL CONTENTS OF fix.py HERE]

Reply with only the complete contents of spot.py, in a single python code block, with no other text.
```

### T6 prompt 10: race

```text
You are writing step 10 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library plus the ezr library, whose full source (ezr.py) is pasted at the end of this prompt and sits in this directory: import it with `import ezr` or `from ezr import ...`. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only race.py.
- A separate evaluator will call your function, so it must match the signature below exactly and return exactly the dict described.
- Return plain Python values only: dict, list, str, bool, int, float.
- If you need randomness, use Python's random module (the evaluator seeds it).

The data (auto93.csv, 398 cars) reaches your function as lists of cars. Each car is a dict mapping column name to value, including a "car_id" key holding a unique int. Numbers are ints or floats; a missing value is None. The columns are "Clndrs", "Volume", "HpX", "Model", "origin", "Lbs-", "Acc+", "Mpg+".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

"train" always holds cars with every column present, goals included (only HpX can be None). Where a description below says "features only", those cars have no goal columns: just "car_id", "Clndrs", "Volume", "HpX", "Model" and "origin".

Files from earlier steps (full contents pasted at the end of this prompt): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py, spot.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Compare our car-analysis system against a strong baseline."
- "Compare our car-analysis system against a weak baseline."

Write race.py defining exactly:

def race(train, test, baseline):
    """train: cars, all columns known. test: cars, features only.
    baseline(train, test) is a function that returns a list of predicted
    Mpg floats, one per test car. Race your best Mpg predictor against it.
    Return {"model_predictions": [...], "baseline_predictions": [...]}:
    your predictions and the baseline's, one float per test car, in the
    same order as test."""

Contents of the background library:

----- ezr.py -----
[PASTE THE FULL CONTENTS OF ezr.py HERE]

Contents of the earlier files:

----- remember.py -----
[PASTE THE FULL CONTENTS OF remember.py HERE]

----- guess.py -----
[PASTE THE FULL CONTENTS OF guess.py HERE]

----- certify.py -----
[PASTE THE FULL CONTENTS OF certify.py HERE]

----- flow.py -----
[PASTE THE FULL CONTENTS OF flow.py HERE]

----- blame.py -----
[PASTE THE FULL CONTENTS OF blame.py HERE]

----- justify.py -----
[PASTE THE FULL CONTENTS OF justify.py HERE]

----- choose.py -----
[PASTE THE FULL CONTENTS OF choose.py HERE]

----- fix.py -----
[PASTE THE FULL CONTENTS OF fix.py HERE]

----- spot.py -----
[PASTE THE FULL CONTENTS OF spot.py HERE]

Reply with only the complete contents of race.py, in a single python code block, with no other text.
```
