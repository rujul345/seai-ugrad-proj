from itertools import product
from math import fsum

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def fix(train, car, target, allowed_changes):
    """Find a low-cost feature change and the closest qualifying training car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    names = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[name] for name in names)
    training_inputs = [tuple(row[name] for name in names) for row in train]
    observed = [sorted(set(values)) for values in zip(*training_inputs)]
    spans = [values[-1] - values[0] for values in observed]
    goals = tuple(target)

    def meets(values):
        return all(
            value <= target[goal] if goal.endswith("-") else value >= target[goal]
            for goal, value in zip(goals, values)
        )

    def cost(values):
        return fsum(
            allowed_changes.get(name, 1.0) * abs(value - old) / span
            for name, value, old, span in zip(names, values, original, spans)
            if span
        )

    training_goals = [tuple(row[goal] for goal in goals) for row in train]
    qualifying_profiles = set()
    alternative_key = None
    for row, inputs, values in zip(train, training_inputs, training_goals):
        if meets(values):
            qualifying_profiles.add(inputs)
            key = (cost(inputs), int(row["car_id"]))
            if alternative_key is None or key < alternative_key:
                alternative_key = key
                result["alternative_id"] = key[1]

    if not any(name in allowed_changes for name in names):
        return result

    # Search combinations of observed values, keeping the original value
    # available so the search can leave any feature unchanged.
    options = [
        sorted(set(values) | {old}) if name in allowed_changes else [old]
        for name, values, old in zip(names, observed, original)
    ]
    candidates = [values for values in product(*options) if values != original]
    if not candidates:
        return result

    def encode(rows):
        return np.asarray([
            (cylinders, volume, year, int(origin == 1), int(origin == 2),
             int(origin == 3))
            for cylinders, volume, year, origin in rows
        ], dtype=float)

    training_features = encode(training_inputs)
    candidate_features = encode(candidates)
    feasible = np.ones(len(candidates), dtype=bool)
    for index, goal in enumerate(goals):
        model = GradientBoostingRegressor(
            n_estimators=180,
            learning_rate=0.04,
            max_depth=3,
            min_samples_leaf=min(5, max(1, len(train) // 4)),
            random_state=0,
        )
        model.fit(training_features, [values[index] for values in training_goals])
        predicted = model.predict(candidate_features)
        if goal.endswith("-"):
            feasible &= predicted <= target[goal]
        else:
            feasible &= predicted >= target[goal]

    known_profiles = set(training_inputs)
    best_key = None
    for values, predicted_feasible in zip(candidates, feasible):
        # Use measured outcomes wherever this exact feature profile is known.
        if values in known_profiles:
            predicted_feasible = values in qualifying_profiles
        if predicted_feasible:
            changes = {
                name: value
                for name, value, old in zip(names, values, original)
                if value != old
            }
            key = (cost(values), len(changes), values)
            if best_key is None or key < best_key:
                best_key = key
                result["changes"] = changes

    return result
