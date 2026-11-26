from itertools import product
from math import fsum

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find the cheapest predicted repair and the closest qualifying car."""
    features = ("Clndrs", "Volume", "Model", "origin")
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    observed = {
        column: sorted({known[column] for known in train})
        for column in features
    }
    scales = {
        column: values[-1] - values[0] or 1.0
        for column, values in observed.items()
    }

    def difference(column, value):
        return (
            allowed_changes.get(column, 1.0)
            * abs(value - car[column])
            / scales[column]
        )

    def meets(value, goal, threshold):
        return value <= threshold if goal.endswith("-") else value >= threshold

    qualifying = (
        known for known in train
        if all(meets(known[goal], goal, limit) for goal, limit in target.items())
    )
    alternative = min(
        qualifying,
        key=lambda known: (
            fsum(difference(column, known[column]) for column in features),
            known["car_id"],
        ),
        default=None,
    )
    if alternative is not None:
        result["alternative_id"] = alternative["car_id"]

    references = [known for known in train if known["car_id"] != car["car_id"]]
    columns = [column for column in features if column in allowed_changes]
    if not references or not columns:
        return result

    # Guess returns a weighted average, so each goal is bounded by the
    # reference values. Use the same predictor for every requested goal.
    models = []
    for goal, limit in target.items():
        values = [known[goal] for known in references]
        best = min(values) if goal.endswith("-") else max(values)
        if not meets(best, goal, limit):
            return result
        goal_train = references if goal == "Mpg+" else [
            dict(known, **{"Mpg+": known[goal]}) for known in references
        ]
        models.append((goal, limit, goal_train))

    # Search combinations of observed values, including the original value
    # for each feature so that any subset of allowed changes can be tried.
    options = [
        [
            (value, difference(column, value), value != car[column])
            for value in sorted(set(observed[column]) | {car[column]})
        ]
        for column in columns
    ]
    candidates = sorted(
        (fsum(cost for _, cost, _ in choices), count, choices)
        for choices in product(*options)
        if (count := sum(changed for _, _, changed in choices))
    )

    for _, _, choices in candidates:
        changes = {
            column: value
            for column, (value, _, changed) in zip(columns, choices)
            if changed
        }
        revised = dict(car, **changes)
        if all(
            meets(guess(goal_train, [revised])["mpg"][0], goal, limit)
            for goal, limit, goal_train in models
        ):
            result["changes"] = changes
            break

    return result
