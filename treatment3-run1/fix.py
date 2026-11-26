import random
from itertools import product
from math import fsum

from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted change and the closest measured match."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    names = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[name] for name in names)
    rows = [tuple(row[name] for name in names) for row in train]
    observed = [sorted(set(column)) for column in zip(*rows)]
    spans = [values[-1] - values[0] for values in observed]
    weights = [allowed_changes.get(name, 1.0) for name in names]

    def meets_target(row):
        return all(
            row[goal] <= threshold if goal.endswith("-") else row[goal] >= threshold
            for goal, threshold in target.items()
        )

    def distance(values):
        return fsum(
            weight * abs(value - old) / span
            for value, old, span, weight in zip(values, original, spans, weights)
            if span
        )

    labels = [meets_target(row) for row in train]
    matches = [index for index, qualifies in enumerate(labels) if qualifies]
    if not matches:
        return result

    nearest = min(
        matches,
        key=lambda index: (distance(rows[index]), train[index]["car_id"]),
    )
    result["alternative_id"] = int(train[nearest]["car_id"])

    options = []
    for name, old, values in zip(names, original, observed):
        if name not in allowed_changes:
            options.append((old,))
        elif old not in values and values[0] <= old <= values[-1]:
            options.append(sorted([*values, old]))
        else:
            options.append(values)

    candidates = sorted(
        (values for values in product(*options) if values != original),
        key=lambda values: (
            distance(values),
            sum(value != old for value, old in zip(values, original)),
            values,
        ),
    )
    if not candidates:
        return result

    # Prefer measured outcomes when the entire feature combination was observed.
    successes = {}
    counts = {}
    for values, qualifies in zip(rows, labels):
        counts[values] = counts.get(values, 0) + 1
        successes[values] = successes.get(values, 0) + int(qualifies)

    def encode(values):
        cylinders, volume, year, origin = values
        return [cylinders, volume, year, int(origin == 2), int(origin == 3)]

    models = ()
    if len(matches) < len(train):
        training_features = [encode(values) for values in rows]
        models = (
            ExtraTreesClassifier(
                n_estimators=192,
                min_samples_leaf=3,
                random_state=random.randrange(2**32),
            ),
            GradientBoostingClassifier(
                n_estimators=120,
                learning_rate=0.04,
                max_depth=2,
                min_samples_leaf=5,
                random_state=random.randrange(2**32),
            ),
        )
        for model in models:
            model.fit(training_features, labels)

    # Evaluate in cost order and stop at the first qualifying candidate.
    batch_size = 512
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        unseen = [values for values in batch if values not in counts]
        predictions = {}
        if models and unseen:
            features = [encode(values) for values in unseen]
            trees, boosting = models
            probabilities = (
                trees.predict_proba(features)[:, 1]
                + boosting.predict_proba(features)[:, 1]
            ) / 2
            predictions = dict(zip(unseen, probabilities))

        for values in batch:
            if values in counts:
                qualifies = 2 * successes[values] >= counts[values]
            else:
                qualifies = not models or predictions[values] >= 0.5
            if qualifies:
                result["changes"] = {
                    name: value
                    for name, value, old in zip(names, values, original)
                    if value != old
                }
                return result

    return result
