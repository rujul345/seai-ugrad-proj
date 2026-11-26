from itertools import combinations

import ezr


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted fix and the closest measured alternative."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")
    query = tuple(car[name] for name in features)
    rows = [tuple(example[name] for name in features) for example in train]
    goal_names = tuple(target)
    thresholds = tuple(target[name] for name in goal_names)
    directions = tuple(-1 if name.endswith("-") else 1 for name in goal_names)
    goals = [tuple(example[name] for name in goal_names) for example in train]
    observed = [set(values) for values in zip(*rows)]
    spans = [max(values) - min(values) for values in observed]

    def meets(values):
        return all(
            direction * (value - threshold) >= 0
            for value, threshold, direction in zip(values, thresholds, directions)
        )

    def normalized_difference(index, value):
        difference = abs(value - query[index])
        return difference / spans[index] if spans[index] else float(difference != 0)

    alternatives = []
    for example, row, values in zip(train, rows, goals):
        if meets(values):
            distance = sum(
                normalized_difference(index, value)
                if name != "origin" else float(value != query[index])
                for index, (name, value) in enumerate(zip(features, row))
            )
            alternatives.append((distance, example["car_id"]))

    if alternatives:
        result["alternative_id"] = min(alternatives)[1]

    editable = [
        index for index, name in enumerate(features) if name in allowed_changes
    ]
    if not editable:
        return result

    # Try observed values, including partial transfers from each donor car.
    candidates = set()
    for row in set(rows):
        differing = [index for index in editable if row[index] != query[index]]
        for count in range(1, len(differing) + 1):
            for indices in combinations(differing, count):
                candidates.add(tuple((index, row[index]) for index in indices))

    def change_key(edits):
        cost = sum(
            allowed_changes[features[index]] * normalized_difference(index, value)
            for index, value in edits
        )
        return cost, len(edits), edits

    table = ezr.Tbl([list(features), *rows])
    feature_weights = (0.5, 2.0, 1.5, 0.15)
    distances = [
        {
            value: [
                weight * ezr.gap(column, value, row[column.at]) ** 2
                for row in rows
            ]
            for value in values | {query[column.at]}
        }
        for column, weight, values in zip(table.x, feature_weights, observed)
    ]
    exact_goals = {}
    for row, values in zip(rows, goals):
        exact_goals.setdefault(row, []).append(values)

    def predict(proposal):
        exact = exact_goals.get(proposal)
        if exact:
            return tuple(sum(values) / len(exact) for values in zip(*exact))

        gaps = [by_value[value] for by_value, value in zip(distances, proposal)]
        ranked = sorted(zip(map(sum, zip(*gaps)), goals), key=lambda pair: pair[0])
        cutoff = ranked[min(8, len(ranked) - 1)][0]
        neighbors = [
            (1.0 / (0.02 + distance), values)
            for distance, values in ranked
            if distance <= cutoff
        ]
        total_weight = sum(weight for weight, _ in neighbors)
        return tuple(
            sum(weight * values[index] for weight, values in neighbors) / total_weight
            for index in range(len(goal_names))
        )

    for edits in sorted(candidates, key=change_key):
        proposal = list(query)
        for index, value in edits:
            proposal[index] = value
        if meets(predict(tuple(proposal))):
            result["changes"] = {features[index]: value for index, value in edits}
            break

    return result
