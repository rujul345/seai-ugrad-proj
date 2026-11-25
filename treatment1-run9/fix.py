from math import fsum


def fix(train, car, target, allowed_changes):
    """Find a low-cost change supported by nearby cars and a measured alternative."""
    features = ("Clndrs", "Volume", "Model", "origin")
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    def meets_target(row):
        return all(
            row[goal] <= threshold if goal.endswith("-") else row[goal] >= threshold
            for goal, threshold in target.items()
        )

    rows = [
        (tuple(row[name] for name in features), meets_target(row), row["car_id"])
        for row in train
    ]
    passing = [(values, car_id) for values, meets, car_id in rows if meets]
    if not passing:
        return result

    original = tuple(car[name] for name in features)
    spans = []
    for index in range(len(features)):
        values = [row[index] for row, _, _ in rows]
        spans.append(max(values) - min(values))

    def distance(first, second):
        return fsum(
            abs(first[index] - second[index]) / spans[index]
            for index in range(len(features) - 1)
            if spans[index]
        ) + (first[-1] != second[-1])

    result["alternative_id"] = min(
        passing, key=lambda entry: (distance(original, entry[0]), entry[1])
    )[1]

    # Try every subset of the allowed differences found on each passing car.
    candidates = set()
    for values, _ in passing:
        variants = [original]
        for index, name in enumerate(features):
            if name in allowed_changes and values[index] != original[index]:
                variants += [
                    variant[:index] + (values[index],) + variant[index + 1:]
                    for variant in variants
                ]
        candidates.update(variants[1:])

    def change_rank(values):
        changed = [
            index for index in range(len(features))
            if values[index] != original[index]
        ]
        cost = fsum(
            allowed_changes[features[index]]
            * abs(values[index] - original[index])
            / (spans[index] or 1)
            for index in changed
        )
        return cost, len(changed), values

    failing = [values for values, meets, _ in rows if not meets]
    for values in sorted(candidates, key=change_rank):
        # Require the nearest passing example to be closer than any failure.
        nearest_passing = min(distance(values, row) for row, _ in passing)
        if any(distance(values, row) <= nearest_passing for row in failing):
            continue
        result["changes"] = {
            name: values[index]
            for index, name in enumerate(features)
            if values[index] != original[index]
        }
        break

    return result
