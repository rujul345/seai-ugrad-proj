import ezr


def fix(train, car, target, allowed_changes):
    """Find the cheapest observed qualifying edit and the closest qualifying car."""
    features = ("Clndrs", "Volume", "Model", "origin")

    qualifying = [
        example
        for example in train
        if all(
            example[goal] >= threshold if goal.endswith("+")
            else example[goal] <= threshold
            for goal, threshold in target.items()
        )
    ]
    if not qualifying:
        return {"changes": {}, "alternative_id": None}

    table = ezr.Tbl([
        list(features),
        *([example[name] for name in features] for example in train),
    ])
    query = [car[name] for name in features]
    alternative = min(
        qualifying,
        key=lambda example: (
            ezr.xdist(table, query, [example[name] for name in features]),
            example["car_id"],
        ),
    )

    weights = {}
    for name in features:
        if name in allowed_changes:
            values = [example[name] for example in train]
            # Use one unit of scale for a column with no observed variation.
            span = max(values) - min(values) or 1
            weights[name] = allowed_changes[name] / span

    changes = {}
    best_key = None
    for example in qualifying:
        proposed = {
            name: example[name]
            for name in features
            if example[name] != car[name]
        }
        # The edited inputs must match a car with measured qualifying goals.
        if not proposed or any(name not in weights for name in proposed):
            continue

        cost = sum(
            weights[name] * abs(value - car[name])
            for name, value in proposed.items()
        )
        key = (cost, len(proposed), example["car_id"])
        if best_key is None or key < best_key:
            changes = proposed
            best_key = key

    return {"changes": changes, "alternative_id": alternative["car_id"]}
