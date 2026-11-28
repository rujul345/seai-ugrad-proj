from itertools import product
from math import fsum

import ezr
from guess import guess


def fix(train, car, target, allowed_changes):
    """Return the lowest-cost predicted fix and the nearest qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")

    def meets(goal, value):
        threshold = target[goal]
        return value >= threshold if goal.endswith("+") else value <= threshold

    qualifying = [
        row for row in train
        if all(meets(goal, row[goal]) for goal in target)
    ]
    if qualifying:
        table = ezr.Tbl([features, *([row[name] for name in features] for row in train)])
        original = [car[name] for name in features]
        alternative = min(
            qualifying,
            key=lambda row: (
                ezr.xdist(table, original, [row[name] for name in features]),
                row["car_id"],
            ),
        )
        result["alternative_id"] = alternative["car_id"]

    if not allowed_changes or not target:
        return result

    # The neighbor predictor averages measured values with positive weights.
    # A threshold outside that range cannot be met by any candidate.
    pass_counts = {
        goal: sum(meets(goal, row[goal]) for row in train)
        for goal in target
    }
    if not all(pass_counts.values()):
        return result

    # Reuse the MPG predictor for each goal by supplying that goal as its label.
    goals = sorted(target, key=pass_counts.get)
    references = {
        goal: [
            {**{name: row[name] for name in features}, "Mpg+": row[goal]}
            for row in train
        ]
        for goal in goals
    }

    names = [name for name in features if name in allowed_changes]
    options = []
    for name in names:
        observed = sorted({row[name] for row in train})
        span = observed[-1] - observed[0]
        old = car[name]
        choices = [(0.0, old)]
        for value in observed:
            if value != old:
                # Use a unit scale when the training column is constant.
                cost = allowed_changes[name] * (abs(value - old) / (span or 1))
                choices.append((cost, value))
        options.append(choices)

    candidates = []
    for choices in product(*options):
        changes = {
            name: value for name, (_, value) in zip(names, choices)
            if value != car[name]
        }
        if changes:
            cost = fsum(cost for cost, _ in choices)
            candidates.append((cost, changes))

    candidates.sort(key=lambda candidate: (candidate[0], len(candidate[1])))
    original_features = {name: car[name] for name in features}
    for _, changes in candidates:
        query = {**original_features, **changes}
        if all(
            meets(goal, guess(references[goal], [query])["mpg"][0])
            for goal in goals
        ):
            result["changes"] = changes
            break

    return result
