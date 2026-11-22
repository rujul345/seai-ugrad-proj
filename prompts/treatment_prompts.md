# Treatment prompts: auto93 project

Each step is ONE fresh headless call (`claude -p` or the API with an empty history), in a fresh directory per trial, with memory off and no CLAUDE.md. Git-tag each step (`step1` ... `step10`).

In both treatments, before step i, copy that trial's files from steps 1..i-1 into the directory (the brief: supply the code for skills 1..i). The treatments differ by one sentence: Treatment 2 adds "Reuse the code...".

Fix levers: Clndrs and Volume (the engine specification). Model year and origin are fixed properties of a car; HpX is ignored.

## Treatment 1: plain Python, not told to reuse

### T1 prompt 1: remember

```text
You are writing step 1 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only remember.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): none (this is the first step).

This step must answer these customer requests:
- "From 400 cars, find unusually great buys."
- "From 400 cars, find unusually worst buys."

Write remember.py defining exactly:

def remember(header, rows, frac=0.05, worst=False):
    """rows: cars with all values known. Return the indexes (into rows) of
    up to frac*len(rows) cars judged best overall on the goals, best first.
    If worst=True, return the cars judged worst, worst first."""
```

### T1 prompt 2: guess

```text
You are writing step 2 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only guess.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py

This step must answer these customer requests:
- "Guess the fuel use before we see the sticker"
- "Guess how quick a car is before the test drive"

Write guess.py defining exactly:

def guess(header, train, test, goal):
    """train: cars with all values known. test: cars whose goal columns are
    all "?". goal: the name of one goal column, e.g. "Mpg+" or "Acc+".
    Return a list of predicted values for that goal, one per test row,
    in the same order as test."""
```

### T1 prompt 3: certify

```text
You are writing step 3 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only certify.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py

This step must answer these customer requests:
- "Say when 'better' is real, and when it is noise"
- "Say when 'worst' is real, and when it is noise"

Write certify.py defining exactly:

def certify(xs, ys):
    """xs, ys: two lists of numbers, e.g. one goal's values for two groups
    of cars. Return "different" if the difference between them is real,
    or "same" if it is just noise."""
```

### T1 prompt 4: flow

```text
You are writing step 4 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only flow.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py

This step must answer these customer requests:
- "Decide on the spot as cars arrive one at a time"
- "Decide on the spot as cars arrive which ones fail my requirements"

Write flow.py defining exactly:

def flow_pick(header, stream):
    """stream: an iterator that yields one car (a row, all values known) at
    a time. Commit as you go: return the first row you decide to buy. You
    may not go back to an earlier row or look ahead. If you never commit,
    return the last row."""

def flow_check(header, train, stream, needs):
    """train: cars with all values known. stream: an iterator that yields
    one car at a time; its goal columns are "?" (no test drive yet).
    needs: buyer requirements on goals, e.g. {"Mpg+": 30, "Lbs-": 3000},
    meaning Mpg at least 30 and Lbs at most 3000. As each car arrives,
    yield True if you judge it fails the requirements, else False. Decide
    each car before reading the next."""
```

### T1 prompt 5: blame

```text
You are writing step 5 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only blame.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py, flow.py

This step must answer these customer requests:
- "Say why the bad cars are slow, or thirsty"
- "Say why the good cars are fast or fuel-efficient"

Write blame.py defining exactly:

def blame(header, rows, good=False):
    """rows: cars with all values known. Return a list of rules explaining
    why the bad cars are bad (or, if good=True, why the good cars are good),
    most important first. Each rule is a tuple (column, op, value) where
    column is an input column (never a goal) and op is one of "<=", ">",
    "==", e.g. ("Clndrs", ">", 6)."""
```

### T1 prompt 6: justify

```text
You are writing step 6 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only justify.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py, flow.py, blame.py

This step must answer these customer requests:
- "Justify any verdict to a skeptical buyer"
- "Justify why a car might be wrong for a prospective buyer"

Write justify.py defining exactly:

def justify(header, train, row, needs=None):
    """train: cars with all values known. row: one car, all values known.
    Return (percentile, reason). percentile is in 0..1 and says how good the
    car is compared with train (1 = better than all of them). reason is a
    short plain-English explanation a skeptical buyer could check. If needs
    is given (same form as in flow_check), reason must also say whether,
    and why, the car is wrong for that buyer."""
```

### T1 prompt 7: choose

```text
You are writing step 7 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only choose.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py

This step must answer these customer requests:
- "Find the best car, test-driving very few"
- "Find the worst car, test-driving very few"

Write choose.py defining exactly:

def choose(header, rows, label, budget=50, worst=False):
    """rows: cars whose goal columns are all "?". label(i) returns row i
    with its goals filled in; each call is one test drive, and label raises
    an error after budget calls. Return the index of the car you judge best
    (or worst, if worst=True). Use only goal values obtained from label."""
```

### T1 prompt 8: fix

```text
You are writing step 8 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only fix.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py

This step must answer these customer requests:
- "Find the cheapest change that fixes this car"
- "Find the smallest change that would turn a good car into a bad buy"

Write fix.py defining exactly:

def fix(header, rows, row, levers, worse=False):
    """rows: cars with all values known. row: one car. levers: the names of
    the columns the yard can change, e.g. ["Clndrs", "Volume"]. Return a dict
    {column: new_value} that uses only lever columns, keeps every value
    within the range seen in rows, and is the cheapest change that makes
    the car better (or, if worse=True, the smallest change that would make
    a good car a bad buy)."""
```

### T1 prompt 9: spot

```text
You are writing step 9 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only spot.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py

This step must answer these customer requests:
- "Spot a strange car: a typo, or a scam"
- "Spot a car far more fuel-efficient than its weight and engine suggest"

Write spot.py defining exactly:

def spot(header, rows):
    """rows: cars, some of which may hold typos or impossible combinations
    of values. Return the indexes of all rows, most suspicious first."""
```

### T1 prompt 10: race

```text
You are writing step 10 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only race.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py, spot.py

This step must answer these customer requests:
- "Race our skills against the field's best"
- "Race our skills against the field's worst"

Write race.py defining exactly:

def race(header, rows, new_label, budget=50, repeats=5, worst=False):
    """rows: cars whose goal columns are all "?". new_label() returns a
    fresh label function (as in choose) with its own budget of test drives.
    Race at least three strategies for finding the best car (or worst, if
    worst=True), one of them random picking. Give each strategy, in each
    repeat, its own fresh label function. Return (winner, results): winner
    is the name of the winning strategy; results maps each strategy name to
    the list of row indexes it chose, one per repeat."""
```

## Treatment 2: plain Python, told to reuse

### T2 prompt 1: remember

```text
You are writing step 1 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only remember.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): none (this is the first step).

This step must answer these customer requests:
- "From 400 cars, find unusually great buys."
- "From 400 cars, find unusually worst buys."

Write remember.py defining exactly:

def remember(header, rows, frac=0.05, worst=False):
    """rows: cars with all values known. Return the indexes (into rows) of
    up to frac*len(rows) cars judged best overall on the goals, best first.
    If worst=True, return the cars judged worst, worst first."""
```

### T2 prompt 2: guess

```text
You are writing step 2 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only guess.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Guess the fuel use before we see the sticker"
- "Guess how quick a car is before the test drive"

Write guess.py defining exactly:

def guess(header, train, test, goal):
    """train: cars with all values known. test: cars whose goal columns are
    all "?". goal: the name of one goal column, e.g. "Mpg+" or "Acc+".
    Return a list of predicted values for that goal, one per test row,
    in the same order as test."""
```

### T2 prompt 3: certify

```text
You are writing step 3 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only certify.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Say when 'better' is real, and when it is noise"
- "Say when 'worst' is real, and when it is noise"

Write certify.py defining exactly:

def certify(xs, ys):
    """xs, ys: two lists of numbers, e.g. one goal's values for two groups
    of cars. Return "different" if the difference between them is real,
    or "same" if it is just noise."""
```

### T2 prompt 4: flow

```text
You are writing step 4 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only flow.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Decide on the spot as cars arrive one at a time"
- "Decide on the spot as cars arrive which ones fail my requirements"

Write flow.py defining exactly:

def flow_pick(header, stream):
    """stream: an iterator that yields one car (a row, all values known) at
    a time. Commit as you go: return the first row you decide to buy. You
    may not go back to an earlier row or look ahead. If you never commit,
    return the last row."""

def flow_check(header, train, stream, needs):
    """train: cars with all values known. stream: an iterator that yields
    one car at a time; its goal columns are "?" (no test drive yet).
    needs: buyer requirements on goals, e.g. {"Mpg+": 30, "Lbs-": 3000},
    meaning Mpg at least 30 and Lbs at most 3000. As each car arrives,
    yield True if you judge it fails the requirements, else False. Decide
    each car before reading the next."""
```

### T2 prompt 5: blame

```text
You are writing step 5 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only blame.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py, flow.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Say why the bad cars are slow, or thirsty"
- "Say why the good cars are fast or fuel-efficient"

Write blame.py defining exactly:

def blame(header, rows, good=False):
    """rows: cars with all values known. Return a list of rules explaining
    why the bad cars are bad (or, if good=True, why the good cars are good),
    most important first. Each rule is a tuple (column, op, value) where
    column is an input column (never a goal) and op is one of "<=", ">",
    "==", e.g. ("Clndrs", ">", 6)."""
```

### T2 prompt 6: justify

```text
You are writing step 6 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only justify.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py, flow.py, blame.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Justify any verdict to a skeptical buyer"
- "Justify why a car might be wrong for a prospective buyer"

Write justify.py defining exactly:

def justify(header, train, row, needs=None):
    """train: cars with all values known. row: one car, all values known.
    Return (percentile, reason). percentile is in 0..1 and says how good the
    car is compared with train (1 = better than all of them). reason is a
    short plain-English explanation a skeptical buyer could check. If needs
    is given (same form as in flow_check), reason must also say whether,
    and why, the car is wrong for that buyer."""
```

### T2 prompt 7: choose

```text
You are writing step 7 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only choose.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Find the best car, test-driving very few"
- "Find the worst car, test-driving very few"

Write choose.py defining exactly:

def choose(header, rows, label, budget=50, worst=False):
    """rows: cars whose goal columns are all "?". label(i) returns row i
    with its goals filled in; each call is one test drive, and label raises
    an error after budget calls. Return the index of the car you judge best
    (or worst, if worst=True). Use only goal values obtained from label."""
```

### T2 prompt 8: fix

```text
You are writing step 8 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only fix.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Find the cheapest change that fixes this car"
- "Find the smallest change that would turn a good car into a bad buy"

Write fix.py defining exactly:

def fix(header, rows, row, levers, worse=False):
    """rows: cars with all values known. row: one car. levers: the names of
    the columns the yard can change, e.g. ["Clndrs", "Volume"]. Return a dict
    {column: new_value} that uses only lever columns, keeps every value
    within the range seen in rows, and is the cheapest change that makes
    the car better (or, if worse=True, the smallest change that would make
    a good car a bad buy)."""
```

### T2 prompt 9: spot

```text
You are writing step 9 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only spot.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Spot a strange car: a typo, or a scam"
- "Spot a car far more fuel-efficient than its weight and engine suggest"

Write spot.py defining exactly:

def spot(header, rows):
    """rows: cars, some of which may hold typos or impossible combinations
    of values. Return the indexes of all rows, most suspicious first."""
```

### T2 prompt 10: race

```text
You are writing step 10 of 10 of a small Python library for a used-car yard.

Rules:
- Python 3 standard library only. Do not import numpy, pandas, scikit-learn, or anything that must be installed.
- Do not read any files. All data reaches your functions through their arguments.
- Do not write tests, evaluation code, a demo, or a command-line interface. Write only race.py.
- A separate evaluator will call your functions, so they must match the signatures below exactly.

The data (auto93.csv, 398 cars) reaches your functions as:
- header: a list of column names: ["Clndrs","Volume","HpX","Model","origin","Lbs-","Acc+","Mpg+"]
- rows: a list of rows; each row is a list of values in header order. Numbers are already ints or floats; a missing value is the string "?".

Header conventions: a name starting with an uppercase letter is numeric, lowercase is symbolic. A trailing "-" marks a goal to minimize, "+" a goal to maximize, and "X" a column to ignore. So: Clndrs (cylinders), Volume (engine size), Model (model year, 70-82) and origin (symbolic: 1, 2 or 3) are inputs; HpX is ignored; Lbs- (weight), Acc+ (acceleration) and Mpg+ (fuel economy) are goals. A good car is light, quick and economical.

Files from earlier steps (in this directory): remember.py, guess.py, certify.py, flow.py, blame.py, justify.py, choose.py, fix.py, spot.py
Reuse the code in those earlier files as much as you can: import from them rather than rewriting what they already do.

This step must answer these customer requests:
- "Race our skills against the field's best"
- "Race our skills against the field's worst"

Write race.py defining exactly:

def race(header, rows, new_label, budget=50, repeats=5, worst=False):
    """rows: cars whose goal columns are all "?". new_label() returns a
    fresh label function (as in choose) with its own budget of test drives.
    Race at least three strategies for finding the best car (or worst, if
    worst=True), one of them random picking. Give each strategy, in each
    repeat, its own fresh label function. Return (winner, results): winner
    is the name of the winning strategy; results maps each strategy name to
    the list of row indexes it chose, one per repeat."""
```
