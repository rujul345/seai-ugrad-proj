from itertools import product
from math import fsum

from choose import _FEATURES
from guess import guess


def fix(train, car, target, allowed_changes):
    """Find the lowest-cost feature change and the closest qualifying car."""
    if not train:
        return {"changes": {}, "alternative_id": None}

    def passes(value, goal, threshold):
        return value <= threshold if goal.endswith("-") else value >= threshold

    def meets_target(row):
        return all(passes(row[goal], goal, limit) for goal, limit in target.items())

    observed_values = {
        name: sorted({row[name] for row in train}) for name in _FEATURES
    }
    spans = {
        name: values[-1] - values[0] for name, values in observed_values.items()
    }

    def cost(name, value):
        difference = abs(value - car[name])
        span = spans[name]
        # A move to the sole observed value uses one unit of distance.
        distance = difference / span if span else int(difference != 0)
        return allowed_changes.get(name, 1.0) * distance

    def features(row):
        return tuple(row[name] for name in _FEATURES)

    known = {}
    alternative_id = None
    best_alternative = None
    for row in train:
        qualifies = meets_target(row)
        values = features(row)
        known[values] = known.get(values, False) or qualifies
        if qualifies:
            rank = (
                fsum(cost(name, row[name]) for name in _FEATURES),
                row["car_id"],
            )
            if best_alternative is None or rank < best_alternative:
                best_alternative = rank
                alternative_id = row["car_id"]

    original = features(car)
    options = [
        sorted(set(observed_values[name]) | {car[name]})
        if name in allowed_changes
        else [car[name]]
        for name in _FEATURES
    ]
    costs = [
        {value: cost(name, value) for value in values}
        for name, values in zip(_FEATURES, options)
    ]

    best_change = None
    unknown = []
    for values in product(*options):
        if values == original:
            continue
        if values not in known:
            unknown.append(values)
        elif known[values]:
            rank = (
                fsum(prices[value] for prices, value in zip(costs, values)),
                sum(value != old for value, old in zip(values, original)),
                values,
            )
            if best_change is None or rank < best_change:
                best_change = rank

    candidates = []
    for values in unknown:
        rank = (
            fsum(prices[value] for prices, value in zip(costs, values)),
            sum(value != old for value, old in zip(values, original)),
            values,
        )
        if best_change is None or rank < best_change:
            candidates.append(rank)

    for goal, threshold in target.items():
        if not candidates:
            break
        # The existing regressor reads its response from the MPG column.
        rows = (
            train
            if goal == "Mpg+"
            else [{**row, "Mpg+": row[goal]} for row in train]
        )
        predictions = guess(
            rows, [dict(zip(_FEATURES, rank[2])) for rank in candidates]
        )["mpg"]
        candidates = [
            rank
            for rank, prediction in zip(candidates, predictions)
            if passes(prediction, goal, threshold)
        ]

    if candidates:
        best_change = min(candidates)

    changes = {}
    if best_change is not None:
        changes = {
            name: value
            for name, old, value in zip(_FEATURES, original, best_change[2])
            if value != old
        }
    return {"changes": changes, "alternative_id": alternative_id}
