def fix(train, car, target, allowed_changes):
    """Find the lowest-cost observed edit and the closest qualifying car."""
    features = ("Clndrs", "Volume", "Model", "origin")
    editable = tuple(name for name in features if name in allowed_changes)

    qualifying = [
        example
        for example in train
        if all(
            (example[goal] >= threshold if goal.endswith("+")
             else example[goal] <= threshold)
            for goal, threshold in target.items()
        )
    ]
    if not qualifying:
        return {"changes": {}, "alternative_id": None}

    spans = {
        name: max(example[name] for example in train)
        - min(example[name] for example in train)
        for name in features
    }

    def cost(example, names):
        return sum(
            allowed_changes.get(name, 1.0)
            * abs(example[name] - car[name])
            / (spans[name] or 1)
            for name in names
        )

    # Every input contributes to similarity. Inputs without a weight use 1.
    alternative = min(
        qualifying,
        key=lambda example: (cost(example, features), example["car_id"]),
    )

    fixed = tuple(name for name in features if name not in allowed_changes)
    changes = {}
    best_key = None

    # Use measured successes as evidence for complete input configurations.
    for example in qualifying:
        if any(example[name] != car[name] for name in fixed):
            continue
        changed = tuple(name for name in editable if example[name] != car[name])
        if not changed:
            continue
        key = (cost(example, changed), len(changed), example["car_id"])
        if best_key is None or key < best_key:
            best_key = key
            changes = {name: example[name] for name in changed}

    return {"changes": changes, "alternative_id": alternative["car_id"]}
