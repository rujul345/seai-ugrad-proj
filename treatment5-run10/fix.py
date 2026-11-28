from itertools import product


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted fix and the closest qualifying car."""
    features = ("Clndrs", "Volume", "Model", "origin")
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    def meets_target(example):
        return all(
            example[goal] >= threshold if goal.endswith("+")
            else example[goal] <= threshold
            for goal, threshold in target.items()
        )

    examples = [
        (tuple(example[name] for name in features),
         example["car_id"], meets_target(example))
        for example in train
    ]
    passing = [values for values, _, meets in examples if meets]
    if not passing:
        return result

    observed = [sorted({values[i] for values, _, _ in examples})
                for i in range(len(features))]
    spans = [values[-1] - values[0] for values in observed]
    original = tuple(car[name] for name in features)
    weights = [allowed_changes.get(name, 1.0) for name in features]

    def normalized_difference(i, left, right):
        # A constant training column can still differ from the query car.
        return abs(left - right) / (spans[i] or 1)

    _, result["alternative_id"] = min(
        (
            sum(weights[i] * normalized_difference(i, old, new)
                for i, (old, new) in enumerate(zip(original, values))),
            car_id,
        )
        for values, car_id, meets in examples if meets
    )

    editable = [i for i, name in enumerate(features) if name in allowed_changes]
    if not editable:
        return result

    options = [
        [(value, weights[i] * normalized_difference(i, original[i], value))
         for value in sorted({original[i], *observed[i]})]
        for i in editable
    ]
    candidates = []
    for combination in product(*options):
        values = tuple(value for value, _ in combination)
        count = sum(value != original[i] for i, value in zip(editable, values))
        if count:
            candidates.append((sum(cost for _, cost in combination), count, values))
    candidates.sort()

    # Predict joint success from the closest labeled feature profile.
    # Origin is categorical here, while edit costs use the specified formula.
    def distance_gap(i, value, other):
        if features[i] == "origin":
            return int(value != other)
        return normalized_difference(i, value, other)

    # Cache each feature's contribution to every training profile.
    gaps = [
        {
            value: [distance_gap(i, value, row[i]) for row, _, _ in examples]
            for value in (
                [option for option, _ in options[editable.index(i)]]
                if i in editable else [original[i]]
            )
        }
        for i in range(len(features))
    ]
    outcomes = [meets for _, _, meets in examples]

    for _, _, values in candidates:
        edited = list(original)
        for i, value in zip(editable, values):
            edited[i] = value
        distances = (
            sum(parts)
            for parts in zip(*(gaps[i][value] for i, value in enumerate(edited)))
        )
        # Equally close conflicting examples do not establish a fix.
        _, predicted_to_meet = min(zip(distances, outcomes))
        if predicted_to_meet:
            result["changes"] = {
                features[i]: value
                for i, value in zip(editable, values)
                if value != original[i]
            }
            break

    return result
