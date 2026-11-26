from itertools import product
from math import isclose

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted fix and the closest qualifying training car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")
    values = {
        column: sorted({example[column] for example in train})
        for column in features
    }
    spans = {
        column: observed[-1] - observed[0]
        for column, observed in values.items()
    }

    def meets(column, value, threshold):
        if column.endswith("+"):
            return value >= threshold
        return value <= threshold

    def distance(column, value):
        span = spans[column]
        return abs(value - car[column]) / span if span else 0.0

    alternatives = (
        example for example in train
        if all(meets(goal, example[goal], threshold)
               for goal, threshold in target.items())
    )
    alternative = min(
        alternatives,
        key=lambda example: (
            sum(distance(column, example[column]) for column in features),
            example["car_id"],
        ),
        default=None,
    )
    if alternative is not None:
        result["alternative_id"] = alternative["car_id"]

    editable = tuple(column for column in features if column in allowed_changes)
    if not editable:
        return result

    goal_models = []
    for goal, threshold in target.items():
        # A weighted average cannot exceed the observed goal range.
        extreme = max if goal.endswith("+") else min
        if not meets(goal, extreme(example[goal] for example in train), threshold):
            return result

        examples = train if goal == "Mpg+" else [
            dict(example, **{"Mpg+": example[goal]}) for example in train
        ]
        goal_models.append((goal, threshold, examples))

    # Search combinations of observed values, including leaving inputs unchanged.
    options = [
        sorted(set(values[column]) | {car[column]})
        for column in editable
    ]
    candidates = []
    for combination in product(*options):
        changes = {
            column: value
            for column, value in zip(editable, combination)
            if value != car[column]
        }
        if changes:
            cost = sum(
                allowed_changes[column] * distance(column, value)
                for column, value in changes.items()
            )
            candidates.append((cost, len(changes), combination, changes))

    candidates.sort(key=lambda candidate: candidate[:3])
    for _, _, _, changes in candidates:
        variant = dict(car, **changes)
        for goal, threshold, examples in goal_models:
            prediction = guess(examples, [variant])["mpg"][0]
            if not (meets(goal, prediction, threshold)
                    or isclose(prediction, threshold, rel_tol=1e-12)):
                break
        else:
            result["changes"] = changes
            break

    return result
