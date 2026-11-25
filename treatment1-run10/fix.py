from math import fsum


def fix(train, car, target, allowed_changes):
    """Find the cheapest change supported by a qualifying training car."""
    inputs = ("Clndrs", "Volume", "Model", "origin")
    allowed = tuple(column for column in inputs if column in allowed_changes)
    fixed = tuple(column for column in inputs if column not in allowed_changes)

    def meets_target(row):
        return all(
            row[goal] <= threshold if goal.endswith("-") else row[goal] >= threshold
            for goal, threshold in target.items()
        )

    qualifying = [row for row in train if meets_target(row)]
    if not qualifying:
        return {"changes": {}, "alternative_id": None}

    spans = {
        column: max(row[column] for row in train) - min(row[column] for row in train)
        for column in inputs
    }

    def alternative_key(row):
        # Treat origin as categorical when comparing cars for similarity.
        distance = fsum(
            abs(row[column] - car[column]) / spans[column]
            for column in inputs[:-1]
            if spans[column]
        ) + (row["origin"] != car["origin"])
        return distance, row["car_id"]

    alternative = min(qualifying, key=alternative_key)

    best_key = None
    best_changes = {}
    for row in qualifying:
        # Require an observed qualifying combination with all fixed inputs intact.
        if any(row[column] != car[column] for column in fixed):
            continue

        changes = {
            column: row[column]
            for column in allowed
            if row[column] != car[column]
        }
        if not changes:
            continue

        # A constant training column has no range. Use a unit scale if the
        # original car differs from that column's sole observed value.
        cost = fsum(
            allowed_changes[column] * abs(value - car[column]) / (spans[column] or 1)
            for column, value in changes.items()
        )
        key = cost, len(changes), row["car_id"]
        if best_key is None or key < best_key:
            best_key = key
            best_changes = changes

    return {"changes": best_changes, "alternative_id": alternative["car_id"]}
