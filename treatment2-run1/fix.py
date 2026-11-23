from itertools import product as _product

from guess import guess as _guess


def fix(train, car, target, allowed_changes):
    """Return the cheapest predicted qualifying edit and the nearest qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")
    observed = {
        column: sorted({row[column] for row in train})
        for column in features
    }
    spans = {
        column: observed[column][-1] - observed[column][0] or 1
        for column in features if column != "origin"
    }

    def meets_goal(value, goal, limit):
        return value <= limit if goal.endswith("-") else value >= limit

    def difference(column, value):
        if column == "origin":
            return int(value != car[column])
        return abs(value - car[column]) / spans[column]

    def alternative_key(row):
        distance = sum(difference(column, row[column]) for column in features)
        return distance, row["car_id"]

    alternative = min(
        (
            row for row in train
            if all(meets_goal(row[goal], goal, limit)
                   for goal, limit in target.items())
        ),
        key=alternative_key,
        default=None,
    )
    if alternative is not None:
        result["alternative_id"] = alternative["car_id"]

    if all(meets_goal(car[goal], goal, limit) for goal, limit in target.items()):
        return result

    columns = [column for column in features if column in allowed_changes]
    if not columns:
        return result

    goal_models = []
    for goal, limit in target.items():
        # The regressor averages training outcomes, so it cannot predict
        # beyond the observed extrema.
        if not any(meets_goal(row[goal], goal, limit) for row in train):
            return result
        model_rows = (
            train if goal == "Mpg+"
            else [dict(row, **{"Mpg+": row[goal]}) for row in train]
        )
        goal_models.append((goal, limit, model_rows))

    # Allow combinations of observed values, including values drawn from
    # different cars. Keep the original value available for every feature.
    options = []
    for column in columns:
        values = sorted(set(observed[column]) | {car[column]})
        options.append([
            (value, allowed_changes[column] * difference(column, value),
             value != car[column])
            for value in values
        ])

    ranked = []
    for combination in _product(*options):
        changed_count = sum(changed for _, _, changed in combination)
        if changed_count:
            cost = sum(cost for _, cost, _ in combination)
            values = tuple(value for value, _, _ in combination)
            ranked.append((cost, changed_count, values))
    ranked.sort()

    original = {column: car[column] for column in features}
    original.update(car_id=car["car_id"], HpX=car["HpX"])

    # Predict in batches while preserving cost order across all edits.
    batch_size = 32
    for start in range(0, len(ranked), batch_size):
        batch = ranked[start:start + batch_size]
        candidates = [dict(original, **dict(zip(columns, values)))
                      for _, _, values in batch]
        for goal, limit, model_rows in goal_models:
            estimates = _guess(model_rows, candidates)["mpg"]
            candidates = [
                candidate for candidate, estimate in zip(candidates, estimates)
                if meets_goal(estimate, goal, limit)
            ]
            if not candidates:
                break
        if candidates:
            best = candidates[0]
            result["changes"] = {
                column: best[column] for column in columns
                if best[column] != car[column]
            }
            break

    return result