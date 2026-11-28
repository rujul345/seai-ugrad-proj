import ezr


def fix(train, car, target, allowed_changes):
    """Find a low-cost feature edit and the closest qualifying training car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[name] for name in features)
    rows = [tuple(example[name] for name in features) for example in train]
    table = ezr.Tbl([list(features), *rows])

    def meets_target(example):
        return all(
            example[goal] >= threshold if goal.endswith("+")
            else example[goal] <= threshold
            for goal, threshold in target.items()
        )

    qualifies = [meets_target(example) for example in train]
    result["alternative_id"] = min(
        (
            (ezr.xdist(table, original, row), example["car_id"])
            for example, row, passing in zip(train, rows, qualifies)
            if passing
        ),
        default=(0, None),
    )[1]
    if result["alternative_id"] is None:
        return result

    editable = {}
    for index, name in enumerate(features):
        if name in allowed_changes:
            values = [row[index] for row in rows]
            span = max(values) - min(values)
            editable[index] = (allowed_changes[name], span)

    # Try observed combinations of editable values while holding the other
    # inputs fixed. Use the closest observed cars to judge each combination.
    candidates = {
        tuple(value if index in editable else original[index]
              for index, value in enumerate(row))
        for row in rows
    }
    candidates.discard(original)

    def rank(candidate):
        changed = [index for index in editable
                   if candidate[index] != original[index]]
        cost = sum(
            editable[index][0] * abs(candidate[index] - original[index])
            / (editable[index][1] or 1)
            for index in changed
        )
        return cost, len(changed), candidate

    for candidate in sorted(candidates, key=rank):
        nearest_distance = float("inf")
        nearest_qualifies = False
        for row, passing in zip(rows, qualifies):
            distance = ezr.xdist(table, candidate, row)
            if distance < nearest_distance:
                nearest_distance = distance
                nearest_qualifies = passing
            elif distance == nearest_distance:
                nearest_qualifies = nearest_qualifies and passing

        if nearest_qualifies:
            result["changes"] = {
                features[index]: candidate[index]
                for index in editable
                if candidate[index] != original[index]
            }
            break

    return result
