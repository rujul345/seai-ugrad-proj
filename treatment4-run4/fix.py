from itertools import product

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted change and the closest qualifying car."""
    if not train:
        return {"changes": {}, "alternative_id": None}

    features = ("Clndrs", "Volume", "Model", "origin")
    observed = {
        feature: sorted({example[feature] for example in train})
        for feature in features
    }
    spans = {
        feature: values[-1] - values[0]
        for feature, values in observed.items()
    }
    original = tuple(car[feature] for feature in features)

    def meets_goal(goal, value):
        threshold = target[goal]
        return value >= threshold if goal.endswith("+") else value <= threshold

    def distance(values):
        return sum(
            allowed_changes.get(feature, 1.0)
            * abs(value - old) / spans[feature]
            for feature, value, old in zip(features, values, original)
            if spans[feature] > 0
        )

    # Alternatives can differ in any input. Use unit weights for inputs
    # without a supplied weight.
    alternative = min(
        (
            example for example in train
            if all(meets_goal(goal, example[goal]) for goal in target)
        ),
        key=lambda example: (
            distance(tuple(example[feature] for feature in features)),
            example["car_id"],
        ),
        default=None,
    )
    result = {
        "changes": {},
        "alternative_id": None if alternative is None else alternative["car_id"],
    }

    # Try combinations of observed input values, allowing each input to
    # retain its original value.
    options = [
        sorted(set(observed[feature]) | {old})
        if feature in allowed_changes else [old]
        for feature, old in zip(features, original)
    ]
    candidates = sorted(
        (values for values in product(*options) if values != original),
        key=lambda values: (
            distance(values),
            sum(value != old for value, old in zip(values, original)),
            values,
        ),
    )

    # Filter in cost order using the same feature encoding and regression
    # as guess. Reuse its MPG target slot for the other goals.
    for goal in target:
        if not candidates:
            break
        examples = (
            train if goal == "Mpg+"
            else [dict(example, **{"Mpg+": example[goal]}) for example in train]
        )
        inputs = [dict(zip(features, values)) for values in candidates]
        predictions = guess(examples, inputs)["mpg"]
        candidates = [
            values for values, prediction in zip(candidates, predictions)
            if meets_goal(goal, prediction)
        ]

    if candidates:
        result["changes"] = {
            feature: value
            for feature, value, old in zip(features, candidates[0], original)
            if value != old
        }
    return result
