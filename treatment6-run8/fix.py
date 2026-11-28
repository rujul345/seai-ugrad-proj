from itertools import combinations

import ezr

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost change and the nearest car that meets the target."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")

    def meets_target(row):
        return all(
            row[goal] <= threshold if goal.endswith("-") else row[goal] >= threshold
            for goal, threshold in target.items()
        )

    suitable = [row for row in train if meets_target(row)]
    if not suitable:
        return result

    def feature_values(row):
        return tuple(row[name] for name in features)

    original = feature_values(car)
    table = ezr.Tbl([list(features)] + [feature_values(row) for row in train])
    alternative = min(
        suitable,
        key=lambda row: (ezr.xdist(table, original, feature_values(row)), row["car_id"]),
    )
    result["alternative_id"] = alternative["car_id"]

    spans = {}
    for index, name in enumerate(features):
        if name in allowed_changes:
            values = [row[name] for row in train]
            spans[index] = max(values) - min(values)

    observed_successes = {feature_values(row) for row in suitable}
    candidates = {}
    # Try observed feature values from suitable cars, including partial swaps.
    for donor in observed_successes:
        differences = [index for index in spans if donor[index] != original[index]]
        costs = {
            index: (
                allowed_changes[features[index]]
                * abs(donor[index] - original[index])
                / (spans[index] or 1)
            )
            for index in differences
        }
        for count in range(1, len(differences) + 1):
            for changed in combinations(differences, count):
                values = list(original)
                for index in changed:
                    values[index] = donor[index]
                candidates[tuple(values)] = (sum(costs[index] for index in changed), count)

    ranked = sorted(candidates, key=lambda values: (*candidates[values], values))
    measured_match = next(
        (index for index, values in enumerate(ranked) if values in observed_successes),
        len(ranked),
    )
    queries = [dict(zip(features, values)) for values in ranked[:measured_match]]
    predictions = [{} for _ in queries]
    for goal in target:
        if not queries:
            break
        examples = train if goal == "Mpg+" else [
            dict(row, **{"Mpg+": row[goal]}) for row in train
        ]
        for prediction, value in zip(predictions, guess(examples, queries)["mpg"]):
            prediction[goal] = value

    for index, values in enumerate(ranked):
        if index == measured_match or meets_target(predictions[index]):
            result["changes"] = {
                name: value
                for name, old, value in zip(features, original, values)
                if value != old
            }
            break

    return result
