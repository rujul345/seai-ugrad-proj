def fix(train, car, target, allowed_changes):
    features = ("Clndrs", "Volume", "Model", "origin")
    numeric = ("Clndrs", "Volume", "Model")
    if not train:
        return {"changes": {}, "alternative_id": None}

    ranges = {
        name: max(row[name] for row in train) - min(row[name] for row in train)
        for name in features
    }

    def meets(goals):
        return all(
            goals[name] <= threshold if name.endswith("-")
            else goals[name] >= threshold
            for name, threshold in target.items()
        )

    def distance(values, row):
        total = sum(
            ((values[name] - row[name]) / ranges[name]) ** 2
            for name in numeric
            if ranges[name]
        )
        return total + (values["origin"] != row["origin"])

    qualifying = [row for row in train if meets(row)]
    alternative = min(
        qualifying,
        key=lambda row: (distance(car, row), row["car_id"]),
        default=None,
    )
    result = {
        "changes": {},
        "alternative_id": alternative["car_id"] if alternative is not None else None,
    }
    if meets(car):
        return result

    editable = tuple(
        name for name in features if name in allowed_changes and ranges[name]
    )
    if not editable:
        return result

    def change_cost(edits):
        return sum(
            allowed_changes[name] * abs(value - car[name]) / ranges[name]
            for name, value in edits
        )

    # Try observed feature values, including partial edits that keep the
    # original car's other features.
    candidates = set()
    for row in train:
        subsets = [()]
        for name in editable:
            if row[name] != car[name]:
                subsets += [edits + ((name, row[name]),) for edits in subsets]
        candidates.update(subsets[1:])

    def predicted_to_meet(values):
        neighbors = sorted(
            (distance(values, row), row["car_id"], row)
            for row in train
        )
        if neighbors[0][0] == 0:
            nearby = [(1.0, row) for squared, _, row in neighbors if squared == 0]
        else:
            nearby = [
                (1.0 / squared ** 0.5, row)
                for squared, _, row in neighbors[:5]
            ]
        total_weight = sum(weight for weight, _ in nearby)
        estimates = {
            name: sum(weight * row[name] for weight, row in nearby) / total_weight
            for name in target
        }
        return meets(estimates)

    for edits in sorted(candidates, key=lambda edits: (change_cost(edits), len(edits), edits)):
        values = dict(car)
        values.update(edits)
        if predicted_to_meet(values):
            result["changes"] = dict(edits)
            break

    return result