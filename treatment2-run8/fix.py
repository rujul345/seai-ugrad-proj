from itertools import combinations

from guess import guess


def fix(train, car, target, allowed_changes):
    """Return the cheapest supported feature change and the closest qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")
    editable = tuple(name for name in features if name in allowed_changes)
    requirements = [
        (name, threshold, 1 if name.endswith("+") else -1)
        for name, threshold in target.items()
    ]

    def meets(values):
        return all(
            direction * values[name] >= direction * threshold
            for name, threshold, direction in requirements
        )

    spans = {}
    for name in features:
        values = [row[name] for row in train]
        # Use unit scale when training values are constant.
        spans[name] = max(values) - min(values) or 1

    def change_cost(name, value):
        return (
            allowed_changes.get(name, 1.0)
            * abs(value - car[name])
            / spans[name]
        )

    alternative = min(
        (row for row in train if meets(row)),
        key=lambda row: (
            sum(change_cost(name, row[name]) for name in features),
            row["car_id"],
        ),
        default=None,
    )
    if alternative is not None:
        result["alternative_id"] = alternative["car_id"]

    if not editable or meets(car):
        return result

    if any(
        max(direction * row[name] for row in train) < direction * threshold
        for name, threshold, direction in requirements
    ):
        return result

    def profile(row):
        return tuple(row[name] for name in features)

    observed = {}
    for row in train:
        if row["car_id"] != car["car_id"]:
            observed.setdefault(profile(row), []).append(row)

    # Try subsets of values observed together on a training car.
    candidates = set()
    for row in train:
        differences = tuple(
            (name, row[name]) for name in editable if row[name] != car[name]
        )
        for count in range(1, len(differences) + 1):
            candidates.update(combinations(differences, count))

    ordered = sorted(
        candidates,
        key=lambda changes: (
            sum(change_cost(name, value) for name, value in changes),
            len(changes),
            changes,
        ),
    )

    reference = [row for rows in observed.values() for row in rows]
    if not reference:
        return result

    # Reuse the MPG predictor with each requested goal as its response.
    # Keep training order so tied neighbor distances behave as in guess.
    reference = [row for row in train if row["car_id"] != car["car_id"]]
    goal_training = {
        name: [{**row, "Mpg+": row[name]} for row in reference]
        for name in target
    }
    for start in range(0, len(ordered), 32):
        batch = ordered[start:start + 32]
        outcomes = [{} for _ in batch]
        unmatched = []
        for index, changes in enumerate(batch):
            query = {name: car[name] for name in features}
            query.update(changes)
            matches = observed.get(profile(query))
            if matches:
                outcomes[index] = {
                    name: sum(row[name] for row in matches) / len(matches)
                    for name in target
                }
            else:
                unmatched.append((index, query))

        if unmatched:
            queries = [query for _, query in unmatched]
            for name, rows in goal_training.items():
                predictions = guess(rows, queries)["mpg"]
                for (index, _), value in zip(unmatched, predictions):
                    outcomes[index][name] = value

        for changes, values in zip(batch, outcomes):
            if meets(values):
                result["changes"] = dict(changes)
                return result

    return result
