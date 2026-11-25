from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost feature change and a similar qualifying car."""
    if not train:
        return {"changes": {}, "alternative_id": None}

    features = ("Clndrs", "Volume", "Model", "origin")
    editable = tuple(feature for feature in features if feature in allowed_changes)
    original = tuple(car[feature] for feature in features)
    spans = tuple(
        max(example[feature] for example in train)
        - min(example[feature] for example in train)
        for feature in features
    )

    def profile(example):
        return tuple(example[feature] for feature in features)

    def meets_goal(value, goal):
        threshold = target[goal]
        return value <= threshold if goal.endswith("-") else value >= threshold

    def meets_target(example):
        return all(meets_goal(example[goal], goal) for goal in target)

    def change_cost(feature, old, new, span):
        # A constant training column has no observed range to normalize by.
        return allowed_changes.get(feature, 1.0) * abs(new - old) / (span or 1)

    def distance(values):
        return sum(
            change_cost(feature, old, new, span)
            for feature, old, new, span in zip(features, original, values, spans)
        )

    alternative = min(
        (example for example in train if meets_target(example)),
        key=lambda example: (distance(profile(example)), example["car_id"]),
        default=None,
    )
    result = {
        "changes": {},
        "alternative_id": None if alternative is None else alternative["car_id"],
    }

    reference = [example for example in train if example["car_id"] != car["car_id"]]
    if not editable or not reference:
        return result

    observations = {}
    candidates = set()
    for example in train:
        # Try observed combinations of editable values and their single edits.
        edits = tuple(
            (feature, example[feature])
            for feature in editable
            if example[feature] != car[feature]
        )
        if edits:
            candidates.add(edits)
            candidates.update((edit,) for edit in edits)

    for example in reference:
        observations.setdefault(profile(example), []).append(example)

    ranked = []
    for edits in candidates:
        updated = dict(car)
        updated.update(edits)
        values = profile(updated)
        ranked.append((distance(values), len(edits), edits, values))
    ranked.sort()

    # Use measured outcomes for observed profiles and the existing neighbor
    # model to estimate each goal for profiles without measurements.
    models = {
        goal: reference if goal == "Mpg+" else [
            dict(example, **{"Mpg+": example[goal]}) for example in reference
        ]
        for goal in target
    }
    for _, _, edits, values in ranked:
        measured = observations.get(values)
        if measured:
            qualifies = all(meets_target(example) for example in measured)
        else:
            query = dict(zip(features, values))
            qualifies = all(
                meets_goal(guess(examples, [query])["mpg"][0], goal)
                for goal, examples in models.items()
            )
        if qualifies:
            result["changes"] = dict(edits)
            break

    return result
