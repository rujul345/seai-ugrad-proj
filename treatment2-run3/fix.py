from itertools import product

from guess import guess


_FEATURES = ("Clndrs", "Volume", "Model", "origin")


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted change and the closest qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    observed = {
        name: sorted({example[name] for example in train})
        for name in _FEATURES
    }
    spans = {
        name: values[-1] - values[0]
        for name, values in observed.items()
    }

    def meets(goal, value):
        threshold = target[goal]
        return value <= threshold if goal.endswith("-") else value >= threshold

    def distance(name, value):
        if name == "origin":
            return float(value != car[name])
        span = spans[name]
        return abs(value - car[name]) / span if span else 0.0

    def alternative_key(example):
        return (
            sum(
                allowed_changes.get(name, 1.0) * distance(name, example[name])
                for name in _FEATURES
            ),
            example["car_id"],
        )

    alternative = min(
        (
            example for example in train
            if all(meets(goal, example[goal]) for goal in target)
        ),
        key=alternative_key,
        default=None,
    )
    if alternative is not None:
        result["alternative_id"] = alternative["car_id"]

    editable = tuple(name for name in _FEATURES if name in allowed_changes)
    if not editable:
        return result

    # Search combinations of observed values while keeping unedited inputs fixed.
    options = [
        [
            (value, allowed_changes[name] * distance(name, value))
            for value in sorted(set(observed[name]) | {car[name]})
        ]
        for name in editable
    ]
    candidates = []
    for combination in product(*options):
        changes = {
            name: value
            for name, (value, _) in zip(editable, combination)
            if value != car[name]
        }
        if changes:
            cost = sum(cost for _, cost in combination)
            candidates.append((cost, len(changes), changes))

    candidates.sort(key=lambda candidate: candidate[:2])

    # The neighbor model can predict each goal by using it as the response.
    models = {
        goal: train if goal == "Mpg+" else [
            {**example, "Mpg+": example[goal]} for example in train
        ]
        for goal in target
    }

    batch_size = 64
    for start in range(0, len(candidates), batch_size):
        batch = [
            (changes, {**car, **changes})
            for _, _, changes in candidates[start:start + batch_size]
        ]
        for goal, model in models.items():
            predictions = guess(model, [features for _, features in batch])["mpg"]
            batch = [
                candidate
                for candidate, prediction in zip(batch, predictions)
                if meets(goal, prediction)
            ]
            if not batch:
                break
        if batch:
            result["changes"] = batch[0][0]
            break

    return result
