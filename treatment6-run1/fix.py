from itertools import chain, combinations
from math import fsum

import ezr
from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted change and the nearest measured match."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")
    editable = tuple(name for name in features if name in allowed_changes)

    def meets(name, value):
        threshold = target[name]
        return value <= threshold if name.endswith("-") else value >= threshold

    def feature_row(known):
        return [known[name] for name in features]

    table = ezr.Tbl(chain([features], map(feature_row, train)))
    original = feature_row(car)
    matches = (
        (ezr.xdist(table, original, row), known["car_id"])
        for known, row in zip(train, table.rows)
        if all(meets(name, known[name]) for name in target)
    )
    nearest = min(matches, default=None)
    if nearest is not None:
        result["alternative_id"] = nearest[1]

    if not editable or all(meets(name, car[name]) for name in target):
        return result

    scales = {}
    for name in editable:
        values = [known[name] for known in train]
        span = max(values) - min(values)
        scales[name] = allowed_changes[name] / (span or 1)

    # Try subsets of each observed input profile, retaining the car's other inputs.
    candidates = {}
    for known in train:
        differences = tuple(
            (name, known[name]) for name in editable if known[name] != car[name]
        )
        for size in range(1, len(differences) + 1):
            for edits in combinations(differences, size):
                if edits not in candidates:
                    candidates[edits] = fsum(
                        scales[name] * abs(value - car[name])
                        for name, value in edits
                    )

    ordered = sorted(candidates, key=lambda edits: (candidates[edits], len(edits), edits))
    # The same neighbor estimator can predict each goal by placing it in
    # the response column expected by guess.
    training_by_goal = {
        name: train if name == "Mpg+" else [
            {**known, "Mpg+": known[name]} for known in train
        ]
        for name in target
    }
    goals = sorted(target, key=lambda name: meets(name, car[name]))

    for start in range(0, len(ordered), 32):
        batch = [
            (edits, {**car, **dict(edits)})
            for edits in ordered[start:start + 32]
        ]
        for name in goals:
            predictions = guess(
                training_by_goal[name], [candidate for _, candidate in batch]
            )["mpg"]
            batch = [
                item for item, value in zip(batch, predictions) if meets(name, value)
            ]
            if not batch:
                break
        if batch:
            result["changes"] = dict(batch[0][0])
            break

    return result
