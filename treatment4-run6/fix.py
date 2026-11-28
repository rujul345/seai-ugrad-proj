from itertools import product
from math import fsum
from statistics import mean

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find the cheapest supported edit and the closest qualifying car."""
    if not train:
        return {"changes": {}, "alternative_id": None}

    columns = ("Clndrs", "Volume", "Model", "origin")
    observed_values = {
        column: sorted({row[column] for row in train}) for column in columns
    }
    spans = {
        column: values[-1] - values[0]
        for column, values in observed_values.items()
    }

    def meets_target(row):
        return all(
            row[goal] <= threshold if goal.endswith("-") else row[goal] >= threshold
            for goal, threshold in target.items()
        )

    def difference(column, value):
        span = spans[column]
        if span:
            return abs(value - car[column]) / span
        return float(value != car[column])

    # Compare whole cars on all four inputs, including those that cannot be edited.
    alternative = min(
        (row for row in train if meets_target(row)),
        key=lambda row: (
            fsum(difference(column, row[column]) for column in columns),
            row["car_id"],
        ),
        default=None,
    )
    result = {
        "changes": {},
        "alternative_id": int(alternative["car_id"]) if alternative is not None else None,
    }

    editable = [
        column for column in columns if column in allowed_changes and spans[column]
    ]
    if not editable:
        return result

    original = tuple(car[column] for column in columns)
    choices = [
        sorted(set(observed_values[column]) | {car[column]})
        if column in editable else [car[column]]
        for column in columns
    ]

    measurements = {}
    for row in train:
        values = tuple(row[column] for column in columns)
        measurements.setdefault(values, []).append(row)

    candidates = []
    for values in product(*choices):
        if values == original:
            continue
        changes = {
            column: new
            for column, old, new in zip(columns, original, values)
            if new != old
        }
        cost = fsum(
            allowed_changes[column] * difference(column, value)
            for column, value in changes.items()
        )
        candidates.append((cost, len(changes), values, changes))
    candidates.sort(key=lambda candidate: candidate[:3])

    # Use measured means for configurations found in training. Once one
    # qualifies, only earlier, cheaper or tie-preferred candidates need estimates.
    unmeasured = []
    for _, _, values, changes in candidates:
        rows = measurements.get(values)
        if rows is None:
            unmeasured.append((values, changes))
        elif meets_target({goal: mean(row[goal] for row in rows) for goal in target}):
            result["changes"] = changes
            break

    # Reuse guess's encoding and regressor for each requested goal.
    survivors = unmeasured
    for goal, threshold in target.items():
        if not survivors:
            break
        training = (
            train if goal == "Mpg+"
            else [dict(row, **{"Mpg+": row[goal]}) for row in train]
        )
        predictions = guess(
            training, [dict(zip(columns, values)) for values, _ in survivors]
        )["mpg"]
        survivors = [
            candidate
            for candidate, prediction in zip(survivors, predictions)
            if (prediction <= threshold if goal.endswith("-") else prediction >= threshold)
        ]

    if survivors:
        result["changes"] = survivors[0][1]
    return result
