from itertools import product
from math import fsum

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted change and the closest qualifying yard car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")
    values = {
        name: sorted({reference[name] for reference in train})
        for name in features
    }
    spans = {name: options[-1] - options[0] for name, options in values.items()}

    def meets_threshold(goal, value):
        threshold = target[goal]
        return value <= threshold if goal.endswith("-") else value >= threshold

    def distance(name, value):
        difference = abs(value - car[name])
        # A constant training column can still differ from the query car.
        return difference / spans[name] if spans[name] else float(difference != 0)

    qualifying = [
        reference for reference in train
        if all(meets_threshold(goal, reference[goal]) for goal in target)
    ]
    if qualifying:
        alternative = min(
            qualifying,
            key=lambda reference: (
                fsum(
                    allowed_changes.get(name, 1.0) * distance(name, reference[name])
                    for name in features
                ),
                reference["car_id"],
            ),
        )
        result["alternative_id"] = int(alternative["car_id"])

    editable = tuple(name for name in features if name in allowed_changes)
    if not editable:
        return result

    # Search combinations of observed values, keeping the original value
    # available in each column so that partial changes are considered.
    options = [sorted(set(values[name]) | {car[name]}) for name in editable]
    candidates = []
    ranks = []
    for combination in product(*options):
        changes = {
            name: value
            for name, value in zip(editable, combination)
            if value != car[name]
        }
        if changes:
            cost = fsum(
                allowed_changes[name] * distance(name, value)
                for name, value in changes.items()
            )
            candidates.append({**car, **changes})
            ranks.append((cost, len(changes), combination))

    if not candidates:
        return result

    # Reuse the MPG regressor for each goal by substituting its training label.
    feasible = list(range(len(candidates)))
    for goal in target:
        goal_train = train if goal == "Mpg+" else [
            {**reference, "Mpg+": reference[goal]} for reference in train
        ]
        predictions = guess(goal_train, [candidates[i] for i in feasible])["mpg"]
        feasible = [
            i for i, prediction in zip(feasible, predictions)
            if meets_threshold(goal, prediction)
        ]
        if not feasible:
            break

    # A qualifying car with identical inputs provides direct measured evidence.
    measured_inputs = {
        tuple(reference[name] for name in features) for reference in qualifying
    }
    feasible.extend(
        i for i, candidate in enumerate(candidates)
        if tuple(candidate[name] for name in features) in measured_inputs
    )
    if feasible:
        best = candidates[min(feasible, key=ranks.__getitem__)]
        result["changes"] = {
            name: best[name] for name in editable if best[name] != car[name]
        }
    return result
