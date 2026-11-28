from itertools import combinations

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost feature change and the closest qualifying car."""
    features = ("Clndrs", "Volume", "Model", "origin")
    result = {"changes": {}, "alternative_id": None}

    def meets_target(values):
        return all(
            values[goal] >= threshold if goal.endswith("+")
            else values[goal] <= threshold
            for goal, threshold in target.items()
        )

    qualifying = [row for row in train if meets_target(row)]
    if not qualifying:
        return result

    bounds = {
        name: (min(row[name] for row in train), max(row[name] for row in train))
        for name in features
    }
    spans = {name: high - low for name, (low, high) in bounds.items()}

    def normalized_difference(name, value):
        difference = abs(value - car[name])
        return difference / spans[name] if spans[name] else float(difference != 0)

    def alternative_key(row):
        distance = sum(
            (row[name] != car[name]) if name == "origin"
            else normalized_difference(name, row[name])
            for name in features
        )
        return distance, row["car_id"]

    result["alternative_id"] = min(qualifying, key=alternative_key)["car_id"]

    editable = tuple(name for name in features if name in allowed_changes)
    if not editable:
        return result

    def profile(row):
        return tuple(row[name] for name in features)

    observed = {profile(row) for row in train}
    supported = {profile(row) for row in qualifying}
    candidates = {}

    # Try each qualifying car's values together and in smaller subsets.
    for row in qualifying:
        different = [name for name in editable if row[name] != car[name]]
        for size in range(1, len(different) + 1):
            for names in combinations(different, size):
                edits = tuple((name, row[name]) for name in names)
                if edits not in candidates:
                    candidates[edits] = sum(
                        allowed_changes[name] * normalized_difference(name, value)
                        for name, value in edits
                    )

    # The earlier nearest-neighbor predictor reads its response from "Mpg+".
    # Put each requested goal in that slot to reuse the same feature model.
    references = {
        goal: [
            {**row, "Mpg+": row[goal]}
            for row in train
            if row["car_id"] != car["car_id"]
        ]
        for goal in target
    }

    for edits in sorted(candidates, key=lambda edits: (candidates[edits], len(edits), edits)):
        changes = dict(edits)
        query = {name: changes.get(name, car[name]) for name in features}
        key = profile(query)
        if key in supported:
            result["changes"] = changes
            break
        if key in observed:
            continue

        predictions = {
            goal: guess(reference, [query])["mpg"][0]
            for goal, reference in references.items()
        }
        if meets_target(predictions):
            result["changes"] = changes
            break

    return result
