from itertools import product
from math import fsum

from guess import guess


def fix(train, car, target, allowed_changes):
    inputs = ("Clndrs", "Volume", "Model", "origin")
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    domains = {name: sorted({row[name] for row in train}) for name in inputs}
    spans = {name: values[-1] - values[0] for name, values in domains.items()}

    def meets(goal, value):
        if goal.endswith("-"):
            return value <= target[goal]
        return value >= target[goal]

    def distance(values, weights):
        return fsum(
            weights[name] * abs(values[name] - car[name]) / spans[name]
            for name in weights
            if spans[name]
        )

    def signature(row):
        return tuple(row[name] for name in inputs)

    qualifying = [row for row in train if all(meets(goal, row[goal]) for goal in target)]
    if qualifying:
        similarity_weights = {name: 1.0 for name in inputs}
        result["alternative_id"] = min(
            qualifying,
            key=lambda row: (distance(row, similarity_weights), row["car_id"]),
        )["car_id"]

    if not allowed_changes:
        return result

    known = {signature(row) for row in train}
    confirmed = {signature(row) for row in qualifying}
    options = [
        sorted(set(domains[name]) | {car[name]})
        if name in allowed_changes and spans[name]
        else [car[name]]
        for name in inputs
    ]

    candidates = []
    for values in product(*options):
        candidate = dict(zip(inputs, values))
        changes = {
            name: candidate[name]
            for name in inputs
            if candidate[name] != car[name]
        }
        if changes and (values not in known or values in confirmed):
            candidates.append(
                (distance(candidate, allowed_changes), len(changes), values, changes)
            )
    candidates.sort(key=lambda item: item[:3])

    # Only candidates ranked ahead of the first measured match need predictions.
    pending = []
    for _, _, values, changes in candidates:
        if values in confirmed:
            result["changes"] = changes
            break
        pending.append((dict(zip(inputs, values)), changes))

    for goal in target:
        if not pending:
            break
        # The existing regressor uses the same inputs for each numeric goal.
        labeled = (
            train if goal == "Mpg+" else [{**row, "Mpg+": row[goal]} for row in train]
        )
        predictions = guess(labeled, [candidate for candidate, _ in pending])["mpg"]
        pending = [
            entry for entry, prediction in zip(pending, predictions)
            if meets(goal, prediction)
        ]

    if pending:
        result["changes"] = pending[0][1]
    return result
