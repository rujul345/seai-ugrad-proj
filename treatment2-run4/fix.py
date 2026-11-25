from itertools import product
from math import fsum, isclose

from guess import guess


_FEATURES = ("Clndrs", "Volume", "Model", "origin")


def _meets(goal, value, threshold):
    return value <= threshold if goal.endswith("-") else value >= threshold


def fix(train, car, target, allowed_changes):
    """Find the cheapest predicted edit and the closest qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    observed = {
        name: sorted({example[name] for example in train})
        for name in _FEATURES
    }
    spans = {name: values[-1] - values[0] for name, values in observed.items()}

    def distance(name, value):
        difference = abs(value - car[name])
        return difference / (spans[name] or 1)

    qualifying = [
        example for example in train
        if all(_meets(goal, example[goal], limit) for goal, limit in target.items())
    ]
    if qualifying:
        closest = min(
            qualifying,
            key=lambda example: (
                fsum(
                    allowed_changes.get(name, 1.0) * distance(name, example[name])
                    for name in _FEATURES
                ),
                example["car_id"],
            ),
        )
        result["alternative_id"] = closest["car_id"]

    names = [name for name in _FEATURES if name in allowed_changes]
    if not names:
        return result

    models = []
    for goal, limit in target.items():
        low = min(example[goal] for example in train)
        high = max(example[goal] for example in train)
        best = low if goal.endswith("-") else high
        if not _meets(goal, best, limit):
            return result
        if _meets(goal, high if goal.endswith("-") else low, limit):
            continue

        # Reuse the MPG neighbor model with the requested goal as its response.
        examples = train if goal == "Mpg+" else [
            dict(example, **{"Mpg+": example[goal]}) for example in train
        ]
        models.append((goal, limit, examples))

    options = []
    for name in names:
        weight = allowed_changes[name]
        options.append([(0.0, False, car[name])] + [
            (weight * distance(name, value), True, value)
            for value in observed[name]
            if value != car[name]
        ])

    def rank(combination):
        return (
            fsum(cost for cost, _, _ in combination),
            sum(changed for _, changed, _ in combination),
        )

    baseline = {name: car[name] for name in _FEATURES}
    for combination in sorted(product(*options), key=rank):
        changes = {
            name: value
            for name, (_, changed, value) in zip(names, combination)
            if changed
        }
        if not changes:
            continue

        candidate = dict(baseline, **changes)
        for goal, limit, examples in models:
            prediction = guess(examples, [candidate])["mpg"][0]
            if not (
                _meets(goal, prediction, limit)
                or isclose(prediction, limit, rel_tol=1e-12, abs_tol=1e-12)
            ):
                break
        else:
            result["changes"] = changes
            break

    return result
