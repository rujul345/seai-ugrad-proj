# Shared Evaluation Specification

All seven treatments (T1–T7) use the same input/output contracts and competency evaluation framework.

## 1. Data Format

All car datasets passed to treatment implementations use plain Python lists of dictionaries. Each dictionary represents one car.

Example:

```python
train = [
    {
        "car_id": 0,
        "Clndrs": 8,
        "Volume": 307,
        "HpX": 130,
        "Model": 70,
        "origin": 1,
        "Lbs-": 3504,
        "Acc+": 12.0,
        "Mpg+": 20
    }
]
```

Each treatment may convert the data into its own internal representation using the libraries permitted for that treatment.

- **T1/T2:** Python standard library only.
- **T3/T4:** Python and scikit-learn.
- **T5/T6:** Python and ezr.
- **T7:** Human implementation, with adapters where necessary.

The evaluation framework may use pandas, NumPy, and scikit-learn independently of the treatment implementations.

The dataset contains 398 cars. Each trial uses 318 training cars and 80 held-out test cars, selected from ten reproducible 80/20 splits.

Test answers must remain hidden whenever a skill is required to predict or discover them.

## 2. Standardized Skill Contracts

Every treatment must implement the following ten functions. Output dictionaries must contain the specified keys.

| Skill | Function signature | Required output |
|---|---|---|
| Remember | `remember(train, k=10)` | `{"best_ids": [...], "worst_ids": [...]}` |
| Guess | `guess(train, test)` | `{"mpg": [...]}` |
| Certify | `certify(group_a, group_b)` | `{"different": bool, "effect": number}` |
| Flow | `flow(train, incoming, threshold=30)` | `{"decisions": [...]}` |
| Blame | `blame(train, car, direction)` | `{"features": [...]}` |
| Justify | `justify(train, car, verdict)` | `{"verdict": str, "features": [...], "reason": str}` |
| Choose | `choose(train, candidates, budget, objective, oracle)` | `{"selected_id": int, "inspected_ids": [...]}` |
| Fix | `fix(train, car, target, allowed_changes)` | `{"changes": {...}, "alternative_id": int or None}` |
| Spot | `spot(train, test)` | `{"scores": [...], "flags": [...]}` |
| Race | `race(train, test, baseline)` | `{"model_predictions": [...], "baseline_predictions": [...]}` |

### Flow

The Flow implementation evaluates incoming cars against a minimum fuel-efficiency threshold of 30 MPG.

Accepted decision representations are:

- `True` or `1` — accept.
- `False` or `0` — reject.
- `"accept"` — accept.
- `"reject"` — reject.

The evaluator converts these representations to Boolean values before calculating accuracy and failure recall.

The actual MPG of incoming cars is hidden from the treatment.

### Choose

The implementation selects the best or worst car from the supplied candidate set using an inspection budget of ten distinct cars per objective.

The `oracle(car_id)` function returns the inspected car's observed goal measurements:

```python
{
    "Lbs-": 2500,
    "Acc+": 18.5,
    "Mpg+": 35
}
```

The oracle records actual inspection requests and enforces the inspection budget.

The evaluator uses the oracle's recorded inspection history rather than trusting the implementation's reported count.

Candidate goal values remain hidden until the corresponding car is inspected.

### Fix

Fix uses a dictionary of goal thresholds and a dictionary of permitted feature modifications.

Example:

```python
target = {
    "Mpg+": 30,
    "Lbs-": 3000
}

allowed_changes = {
    "Clndrs": 1.0,
    "Volume": 1.0,
    "Model": 1.0,
    "origin": 1.0
}
```

The goal is to identify permitted modifications or a suitable alternative car.

The `changes` dictionary contains proposed replacement feature values.

The `alternative_id` identifies a previously observed car satisfying the target requirements, or `None` if no alternative is recommended.

Modification costs are computed using training-set feature ranges and the supplied cost weights.

The current evaluator validates permissible edits, their normalized costs, and whether recommended alternative cars meet the target thresholds. It does not independently verify that proposed edits would achieve the desired performance improvement.

### Race

Race compares predictions against two fixed baseline models:

- **Weak baseline:** Predict the training-set average MPG for every test car.
- **Strong baseline:** Scikit-learn linear regression using the same standardized training and test partitions.

The `baseline` argument is a callable that supplies baseline predictions in test-car order.

The implementation must return its own model predictions and the supplied baseline predictions.

The evaluator independently verifies the baseline predictions and calculates mean absolute error.

## 3. Competency Metrics

| Skill | Primary evaluation metrics |
|---|---|
| Remember | Precision@10 for best and worst cars |
| Guess | MPG MAE, accuracy, balanced accuracy |
| Certify | Decision accuracy, false-positive rate |
| Flow | Classification accuracy, failure recall |
| Blame | Top-feature agreement with reference rankings |
| Justify | Verdict correctness, supporting-feature precision |
| Choose | Selected-car quality and number of inspections |
| Fix | Change-cost validity, changes proposed, valid alternative rate |
| Spot | Anomaly precision, recall, F1 |
| Race | Model MAE, baseline MAE, improvement over baseline |

All treatments are evaluated using the same scoring functions and reference cases.

The reference cases and hidden answers must not be included in treatment prompts or exposed to generated code.

## 4. Running the Competency Evaluation

From the repository root, run:

```bash
python3 experiments/run_competency.py --directory treatment1-run1 --trial 1
```

For Treatment 2, Run 1:

```bash
python3 experiments/run_competency.py --directory treatment2-run1 --trial 1
```

For subsequent runs, change the treatment directory and trial number.

For example:

```bash
python3 experiments/run_competency.py --directory treatment3-run4 --trial 4
```

The evaluator saves JSON reports in `experiments/results/`.

Each skill receives one of the following execution statuses:

- **scored:** The implementation executed and competency metrics were calculated.
- **error:** The implementation or evaluation encountered an error.
- **timeout:** The skill exceeded the allowed evaluation time.

A `scored` status does not automatically mean the implementation passed competency. Competency must be assessed using the reported metric values and any separately defined acceptance thresholds.

## 5. Experimental Consistency

- All treatments use the same twenty agreed requirements.
- Every trial uses its corresponding saved 80/20 data split.
- The ten skills are implemented in the same order.
- The same competency metrics and reference calculations apply across treatments.
- T1/T2 do not receive explicit permission to use external machine-learning libraries.
- Treatments must not access hidden evaluation answers or test labels.
- Official trials must use the same frozen evaluator version.
- Failures and timeouts must be recorded rather than omitted from results.

The initial T1/T2 runs were pilot runs used to validate the evaluation framework and are not included in the official N=10 experimental results.

## 6. Known Evaluation Limitations

- **Flow:** The evaluator checks classification decisions in arrival order but does not independently enforce incremental stream processing.
- **Blame:** Reference feature rankings use a goal-contribution heuristic, rather than causal feature attribution.
- **Justify:** The evaluator checks verdict consistency and supporting feature names but does not assess the written explanation's factual correctness or coherence.
- **Choose:** The oracle enforces the inspection budget, but the execution environment does not currently prevent arbitrary file access by generated code.
- **Fix:** Proposed edits are checked for validity and cost, but their actual effects on vehicle performance are not independently verified.
- **Spot:** Anomaly evaluations use deliberately injected synthetic anomalies.
- **Certify:** The current benchmark uses three group-comparison cases per trial, limiting the resolution of measured accuracy.

These limitations must be considered when interpreting competency results.

## 7. Current Validation Status

The shared evaluation unit-test suite has passed.

The pilot implementations for T1 and T2 have also been executed through the shared competency runner, with all ten skills receiving evaluation scores.

These results confirm the evaluation pipeline is operational. They do not establish that all twenty requirements have been independently demonstrated or that every generated implementation is competent.

Official N=10 experiments will be evaluated separately using the frozen framework.