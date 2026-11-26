from itertools import product
from math import fsum

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted fix and the closest qualifying car in train."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    columns = ("Clndrs", "Volume", "Model", "origin")
    observed = {
        column: sorted({reference[column] for reference in train})
        for column in columns
    }
    spans = {
        column: values[-1] - values[0]
        for column, values in observed.items()
    }

    def meets(goal, value):
        threshold = target[goal]
        return value >= threshold if goal.endswith("+") else value <= threshold

    def distance(column, value):
        # Use one unit as the scale when train has no variation in this column.
        return (
            allowed_changes.get(column, 1.0)
            * abs(value - car[column])
            / (spans[column] or 1)
        )

    alternative = min(
        (
            reference
            for reference in train
            if all(meets(goal, reference[goal]) for goal in target)
        ),
        key=lambda reference: (
            fsum(distance(column, reference[column]) for column in columns),
            reference["car_id"],
        ),
        default=None,
    )
    if alternative is not None:
        result["alternative_id"] = int(alternative["car_id"])

    changeable = tuple(column for column in columns if column in allowed_changes)
    if not changeable:
        return result

    original = {column: car[column] for column in columns}
    # Keep the original value available so a candidate can leave a feature alone.
    options = [
        sorted({original[column], *observed[column]})
        for column in changeable
    ]
    candidates = []
    for values in product(*options):
        changes = {
            column: value
            for column, value in zip(changeable, values)
            if value != original[column]
        }
        if changes:
            cost = fsum(distance(column, value) for column, value in changes.items())
            candidates.append((cost, len(changes), values, changes))

    candidates.sort(key=lambda entry: entry[:3])
    for goal in target:
        if not candidates:
            break
        # Reuse guess's feature encoding and regression for each requested goal.
        examples = (
            train
            if goal == "Mpg+"
            else [dict(reference, **{"Mpg+": reference[goal]}) for reference in train]
        )
        features = [{**original, **entry[3]} for entry in candidates]
        predictions = guess(examples, features)["mpg"]
        candidates = [
            entry
            for entry, prediction in zip(candidates, predictions)
            if meets(goal, prediction)
        ]

    if candidates:
        result["changes"] = candidates[0][3]
    return result
