import ezr
from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost feature change and a nearby car that meets the target."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ["Clndrs", "Volume", "Model", "origin"]
    directions = {goal: 1 if goal.endswith("+") else -1 for goal in target}

    def meets(values):
        return all(
            directions[goal] * (values[goal] - threshold) >= 0
            for goal, threshold in target.items()
        )

    def profile(values):
        return tuple(values[name] for name in features)

    original = profile(car)
    table = ezr.Tbl([features, *(list(profile(row)) for row in train)])
    alternatives = [
        (ezr.xdist(table, original, row), example["car_id"])
        for example, row in zip(train, table.rows)
        if meets(example)
    ]
    if alternatives:
        result["alternative_id"] = min(alternatives)[1]

    editable = [name for name in features if name in allowed_changes]
    if not editable:
        return result

    observed = {name: sorted({row[name] for row in train}) for name in editable}
    spans = {name: values[-1] - values[0] for name, values in observed.items()}

    # Try individual edits and combinations of editable values seen together.
    edits = {
        tuple((name, row[name]) for name in editable if row[name] != car[name])
        for row in train
    }
    edits.update(
        ((name, value),)
        for name, values in observed.items()
        for value in values
        if value != car[name]
    )
    edits.discard(())

    def edit_order(edit):
        cost = sum(
            allowed_changes[name] * abs(value - car[name]) / spans[name]
            for name, value in edit
            if spans[name]
        )
        return cost, len(edit), edit

    ordered_edits = sorted(edits, key=edit_order)

    # Use measured goal means for matching feature profiles.
    measurements = {}
    for row in train:
        measurements.setdefault(profile(row), []).append(row)

    pending = []
    for index, edit in enumerate(ordered_edits):
        changes = dict(edit)
        query = dict(zip(features, original))
        query.update(changes)
        matches = measurements.get(profile(query))
        if matches is None:
            pending.append((index, changes, query))
        elif meets({
            goal: sum(row[goal] for row in matches) / len(matches)
            for goal in target
        }):
            result["changes"] = changes
            break

    # For unseen profiles, reuse the neighbor predictor for each target goal.
    for goal, threshold in target.items():
        if not pending:
            break
        examples = train if goal == "Mpg+" else [
            {**row, "Mpg+": row[goal]} for row in train
        ]
        predictions = guess(examples, [query for _, _, query in pending])["mpg"]
        pending = [
            candidate
            for candidate, prediction in zip(pending, predictions)
            if directions[goal] * (prediction - threshold) >= 0
        ]

    if pending:
        result["changes"] = pending[0][1]
    return result
