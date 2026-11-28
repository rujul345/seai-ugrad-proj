import random
from itertools import product

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted change and the closest qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    columns = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[column] for column in columns)
    inventory = [tuple(row[column] for column in columns) for row in train]
    observed = [sorted(set(values)) for values in zip(*inventory)]
    spans = [values[-1] - values[0] for values in observed]
    goals = tuple(target)
    thresholds = np.asarray([target[goal] for goal in goals], dtype=float)
    directions = np.asarray(
        [-1 if goal.endswith("-") else 1 for goal in goals]
    )

    def distance(values, weights):
        return sum(
            weight * abs(value - old) / span
            for value, old, span, weight in zip(values, original, spans, weights)
            if span and value != old
        )

    def meets(values):
        return np.all((values - thresholds) * directions >= 0, axis=-1)

    measured = np.asarray([[row[goal] for goal in goals] for row in train])
    qualifying = np.flatnonzero(meets(measured))
    if qualifying.size:
        similarity_weights = [allowed_changes.get(column, 1.0) for column in columns]
        closest = min(
            qualifying,
            key=lambda index: (
                distance(inventory[index], similarity_weights),
                train[index]["car_id"],
            ),
        )
        result["alternative_id"] = int(train[closest]["car_id"])

    if not goals or not allowed_changes:
        return result

    options = [
        sorted(set(values) | {old}) if column in allowed_changes else [old]
        for column, old, values in zip(columns, original, observed)
    ]
    change_weights = [allowed_changes.get(column, 0.0) for column in columns]
    candidates = sorted(
        (values for values in product(*options) if values != original),
        key=lambda values: (
            distance(values, change_weights),
            sum(value != old for value, old in zip(values, original)),
            values,
        ),
    )
    if not candidates:
        return result

    # Use measured averages when several cars have the exact same inputs.
    measurements = {}
    for values, outcomes in zip(inventory, measured):
        measurements.setdefault(values, []).append(outcomes)
    measured_meets = {
        values: meets(np.mean(outcomes, axis=0))
        for values, outcomes in measurements.items()
    }

    def encode(values):
        cylinders, volume, year, origin = values
        return [cylinders, volume, year, *(int(origin == code) for code in (1, 2, 3))]

    # Only predict unobserved configurations that could beat a measured option.
    unknown = []
    selected = None
    for values in candidates:
        if values not in measured_meets:
            unknown.append(values)
        elif measured_meets[values]:
            selected = values
            break

    if unknown:
        features = [encode(values) for values in inventory]
        candidate_features = [encode(values) for values in unknown]
        predictions = []
        for outcomes in measured.T:
            if np.all(outcomes == outcomes[0]):
                predictions.append(np.full(len(unknown), outcomes[0]))
                continue

            boosted = GradientBoostingRegressor(
                n_estimators=160,
                learning_rate=0.04,
                max_depth=2,
                min_samples_leaf=4,
                random_state=random.randrange(2**32),
            )
            trees = ExtraTreesRegressor(
                n_estimators=256,
                min_samples_leaf=3,
                random_state=random.randrange(2**32),
            )
            boosted.fit(features, outcomes)
            trees.fit(features, outcomes)
            prediction = (
                boosted.predict(candidate_features) + trees.predict(candidate_features)
            ) / 2
            predictions.append(np.clip(prediction, outcomes.min(), outcomes.max()))

        passing = np.flatnonzero(meets(np.column_stack(predictions)))
        if passing.size:
            selected = unknown[passing[0]]

    if selected is not None:
        result["changes"] = {
            column: value
            for column, old, value in zip(columns, original, selected)
            if value != old
        }
    return result
