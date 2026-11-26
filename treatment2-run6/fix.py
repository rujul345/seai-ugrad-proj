from itertools import combinations

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost feature change and the closest qualifying car."""
    if not train:
        return {"changes": {}, "alternative_id": None}

    columns = ("Clndrs", "Volume", "Model", "origin")
    editable = tuple(column for column in columns if column in allowed_changes)
    spans = {
        column: max(row[column] for row in train)
        - min(row[column] for row in train)
        for column in columns
    }

    def meets_target(row):
        return all(
            row[column] >= threshold if column.endswith("+")
            else row[column] <= threshold
            for column, threshold in target.items()
        )

    def change_cost(column, value):
        return (
            allowed_changes.get(column, 1.0)
            * abs(value - car[column])
            / (spans[column] or 1)
        )

    qualifying = [row for row in train if meets_target(row)]
    if not qualifying:
        return {"changes": {}, "alternative_id": None}

    alternative = min(
        qualifying,
        key=lambda row: (
            sum(change_cost(column, row[column]) for column in columns),
            row["car_id"],
        ),
    )
    result = {"changes": {}, "alternative_id": alternative["car_id"]}
    if not editable:
        return result

    original = tuple(car[column] for column in columns)
    observed = {}
    training_rows = []
    for row in train:
        values = tuple(row[column] for column in columns)
        passed = int(meets_target(row))
        observed.setdefault(values, []).append(passed)
        # Reuse the regression forest to estimate joint target attainment.
        training_rows.append(dict(row, **{"Mpg+": passed}))

    candidates = {}
    for row in train:
        differences = [
            (column, row[column])
            for column in editable
            if row[column] != car[column]
        ]
        for count in range(1, len(differences) + 1):
            for edits in combinations(differences, count):
                changes = dict(edits)
                values = tuple(
                    changes.get(column, value)
                    for column, value in zip(columns, original)
                )
                if values not in candidates:
                    cost = sum(change_cost(column, value) for column, value in edits)
                    candidates[values] = (cost, count, changes)

    ordered = sorted(
        candidates,
        key=lambda values: (candidates[values][0], candidates[values][1], values),
    )
    unobserved = []
    observed_match = None
    for values in ordered:
        outcomes = observed.get(values)
        if outcomes is None:
            unobserved.append(values)
        elif 2 * sum(outcomes) > len(outcomes):
            observed_match = values
            break

    if unobserved:
        feature_rows = [dict(zip(columns, values)) for values in unobserved]
        predictions = guess(training_rows, feature_rows)["mpg"]
        for values, probability in zip(unobserved, predictions):
            if probability > 0.5:
                result["changes"] = candidates[values][2]
                return result

    if observed_match is not None:
        result["changes"] = candidates[observed_match][2]
    return result
