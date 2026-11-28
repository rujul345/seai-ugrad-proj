from itertools import combinations

import ezr
from choose import _FEATURES, _FEATURE_WEIGHTS, _features


def fix(train, car, target, allowed_changes):
    """Find low-cost edits supported by nearby cars and a measured alternative."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    def meets(values):
        return all(
            value <= threshold if name.endswith("-") else value >= threshold
            for (name, threshold), value in zip(target.items(), values)
        )

    rows = [_features(record) for record in train]
    goals = [tuple(record[name] for name in target) for record in train]
    table = ezr.Tbl([list(_FEATURES), *rows])
    original = _features(car)

    qualifying = [
        (ezr.xdist(table, original, row), record["car_id"])
        for record, row, values in zip(train, rows, goals)
        if meets(values)
    ]
    if qualifying:
        result["alternative_id"] = min(qualifying)[1]

    allowed = [
        index for index, name in enumerate(_FEATURES)
        if name in allowed_changes
    ]
    if not allowed:
        return result

    # Build candidates from observed values, including partial donor edits.
    costs = {}
    for index in allowed:
        values = {row[index] for row in rows}
        span = max(values) - min(values)
        weight = allowed_changes[_FEATURES[index]]
        costs[index] = {
            value: weight * abs(value - original[index]) / (span or 1)
            for value in values
        }

    candidates = set()
    for row in rows:
        differences = [
            (index, row[index]) for index in allowed
            if row[index] != original[index]
        ]
        for count in range(1, len(differences) + 1):
            candidates.update(combinations(differences, count))

    def edit_order(edits):
        return (
            sum(costs[index][value] for index, value in edits),
            len(edits),
            edits,
        )

    # Use the same feature weights and neighbor weighting as guess.py.
    # Average each goal in its original units before applying the thresholds.
    weights_by_value = {}
    for column, weight in zip(table.x, _FEATURE_WEIGHTS):
        index = column.at
        query_values = {*costs.get(index, {}), original[index]}
        weights_by_value[index] = {
            value: [
                weight * ezr.gap(column, value, row[index]) ** 2
                for row in rows
            ]
            for value in query_values
        }

    for edits in sorted(candidates, key=edit_order):
        query = original.copy()
        for index, value in edits:
            query[index] = value

        gaps = [weights_by_value[index][value] for index, value in enumerate(query)]
        distances = [sum(parts) for parts in zip(*gaps)]
        exact = [index for index, distance in enumerate(distances) if distance == 0]
        if exact:
            neighbors = [(index, 1.0) for index in exact]
        else:
            nearest = sorted(range(len(rows)), key=distances.__getitem__)[:7]
            neighbors = [(index, 1 / (distances[index] + 0.0025)) for index in nearest]

        total_weight = sum(weight for _, weight in neighbors)
        predicted = [
            sum(weight * goals[index][goal] for index, weight in neighbors)
            / total_weight
            for goal in range(len(target))
        ]
        if meets(predicted):
            result["changes"] = {_FEATURES[index]: value for index, value in edits}
            break

    return result
