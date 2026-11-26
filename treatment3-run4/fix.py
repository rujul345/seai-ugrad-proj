from itertools import product
from random import randrange

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def fix(train, car, target, allowed_changes):
    """Find a low-cost change and the closest car that meets the target."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    columns = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[column] for column in columns)
    observed = [sorted({row[column] for row in train}) for column in columns]
    spans = [values[-1] - values[0] for values in observed]
    scales = np.array([
        allowed_changes.get(column, 1.0) / span if span else 0.0
        for column, span in zip(columns, spans)
    ])

    def meets_target(row):
        return all(
            row[goal] <= threshold if goal.endswith("-") else row[goal] >= threshold
            for goal, threshold in target.items()
        )

    training_inputs = [tuple(row[column] for column in columns) for row in train]
    meets = [meets_target(row) for row in train]
    training_costs = np.abs(np.asarray(training_inputs) - original) @ scales
    qualifying = [index for index, matched in enumerate(meets) if matched]
    if qualifying:
        closest = min(
            qualifying,
            key=lambda index: (training_costs[index], train[index]["car_id"]),
        )
        result["alternative_id"] = train[closest]["car_id"]

    if not any(column in allowed_changes for column in columns):
        return result

    # Search combinations of observed values while keeping other inputs fixed.
    choices = [
        sorted(set(values) | {old}) if column in allowed_changes else [old]
        for column, values, old in zip(columns, observed, original)
    ]
    candidates = list(product(*choices))
    values = np.asarray(candidates)
    differences = values != original
    counts = differences.sum(axis=1)
    costs = np.abs(values - original) @ scales
    order = np.lexsort((np.arange(len(candidates)), counts, costs))

    known_inputs = set(training_inputs)
    successful_inputs = {training_inputs[index] for index in qualifying}
    model_candidates = []
    best = None
    for index in order:
        if counts[index] == 0:
            continue
        candidate = candidates[index]
        if candidate in successful_inputs:
            best = index
            break
        if candidate not in known_inputs:
            model_candidates.append(index)

    if model_candidates:
        origins = np.asarray(observed[-1])

        def encode(inputs):
            return np.column_stack((
                inputs[:, :3],
                inputs[:, 3, None] == origins,
            ))

        training_features = encode(np.asarray(training_inputs))
        for goal, threshold in target.items():
            measured = [row[goal] for row in train]
            minimize = goal.endswith("-")
            if (min(measured) > threshold if minimize else max(measured) < threshold):
                model_candidates = []
                break
            if (max(measured) <= threshold if minimize else min(measured) >= threshold):
                continue

            model = GradientBoostingRegressor(
                n_estimators=160,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=4,
                random_state=randrange(2**32),
            )
            model.fit(training_features, measured)
            predictions = model.predict(encode(values[model_candidates]))
            passes = predictions <= threshold if minimize else predictions >= threshold
            model_candidates = [
                index for index, passed in zip(model_candidates, passes) if passed
            ]
            if not model_candidates:
                break

        if model_candidates:
            best = model_candidates[0]

    if best is not None:
        result["changes"] = {
            column: new
            for column, old, new in zip(columns, original, candidates[best])
            if new != old
        }
    return result
