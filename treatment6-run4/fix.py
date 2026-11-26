from itertools import product
from math import fsum

import ezr
from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted change and a nearby qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")

    def meets(value, goal):
        threshold = target[goal]
        return value >= threshold if goal.endswith("+") else value <= threshold

    qualifying = [
        other for other in train
        if all(meets(other[goal], goal) for goal in target)
    ]
    if qualifying:
        table = ezr.Tbl([
            list(features),
            *([other[name] for name in features] for other in train),
        ])
        original = [car[name] for name in features]

        def similarity(other):
            row = [other[name] for name in features]
            return ezr.xdist(table, original, row), other["car_id"]

        result["alternative_id"] = min(qualifying, key=similarity)["car_id"]

    names = [name for name in features if name in allowed_changes]
    if not names:
        return result

    # The neighbor predictor averages observed outcomes.
    for goal in target:
        best = max if goal.endswith("+") else min
        if not meets(best(other[goal] for other in train), goal):
            return result

    options = []
    for name in names:
        observed = sorted({other[name] for other in train})
        old = car[name]
        weight = allowed_changes[name]
        span = observed[-1] - observed[0]
        choices = [(old, 0.0)]
        for value in observed:
            if value != old:
                # A constant column offers one observed replacement.
                cost = weight * abs(value - old) / span if span else weight
                choices.append((value, cost))
        options.append(choices)

    candidates = []
    for combination in product(*options):
        changes = {
            name: value
            for name, (value, _) in zip(names, combination)
            if value != car[name]
        }
        if changes:
            cost = fsum(cost for _, cost in combination)
            candidates.append((cost, changes))
    candidates.sort(key=lambda candidate: (candidate[0], len(candidate[1])))

    # Reuse the MPG predictor with each requested goal as its response.
    examples = {
        goal: train if goal == "Mpg+" else [
            {**other, "Mpg+": other[goal]} for other in train
        ]
        for goal in target
    }

    batch_size = 64
    for start in range(0, len(candidates), batch_size):
        surviving = [
            changes for _, changes in candidates[start:start + batch_size]
        ]
        for goal, training_rows in examples.items():
            queries = [{**car, **changes} for changes in surviving]
            predictions = guess(training_rows, queries)["mpg"]
            surviving = [
                changes for changes, prediction in zip(surviving, predictions)
                if meets(prediction, goal)
            ]
            if not surviving:
                break
        if surviving:
            result["changes"] = surviving[0]
            break

    return result
