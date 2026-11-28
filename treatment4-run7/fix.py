from itertools import product
from math import fsum

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted change and a similar measured alternative."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    columns = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[column] for column in columns)
    observed = [sorted({row[column] for row in train}) for column in columns]
    # A constant column has no training scale. Use one unit if the query
    # car differs from that constant.
    spans = [values[-1] - values[0] or 1 for values in observed]
    weights = [allowed_changes.get(column, 1.0) for column in columns]

    def distance(values):
        return fsum(
            weight * abs(new - old) / span
            for new, old, weight, span in zip(values, original, weights, spans)
        )

    def meets(value, goal, threshold):
        return value <= threshold if goal.endswith("-") else value >= threshold

    alternatives = (
        row for row in train
        if all(meets(row[goal], goal, threshold)
               for goal, threshold in target.items())
    )
    alternative = min(
        alternatives,
        key=lambda row: (
            distance(tuple(row[column] for column in columns)),
            row["car_id"],
        ),
        default=None,
    )
    if alternative is not None:
        result["alternative_id"] = alternative["car_id"]

    if not allowed_changes:
        return result

    domains = [
        sorted({*values, old}) if column in allowed_changes else (old,)
        for column, values, old in zip(columns, observed, original)
    ]
    candidates = [values for values in product(*domains) if values != original]
    if not candidates:
        return result

    measured = {}
    for row in train:
        values = tuple(row[column] for column in columns)
        measured.setdefault(values, []).append(row)

    for goal, threshold in target.items():
        # Use the average measured outcome for a known feature combination.
        # For new combinations, reuse guess with this goal as its response.
        unseen = [values for values in candidates if values not in measured]
        estimates = {}
        if unseen:
            examples = (
                train if goal == "Mpg+"
                else [{**row, "Mpg+": row[goal]} for row in train]
            )
            features = [dict(zip(columns, values)) for values in unseen]
            estimates.update(zip(unseen, guess(examples, features)["mpg"]))

        for values in candidates:
            if values in measured:
                rows = measured[values]
                estimates[values] = fsum(row[goal] for row in rows) / len(rows)

        candidates = [
            values for values in candidates
            if meets(estimates[values], goal, threshold)
        ]
        if not candidates:
            return result

    best = min(
        candidates,
        key=lambda values: (
            distance(values),
            sum(new != old for new, old in zip(values, original)),
            values,
        ),
    )
    result["changes"] = {
        column: new
        for column, new, old in zip(columns, best, original)
        if new != old
    }
    return result
