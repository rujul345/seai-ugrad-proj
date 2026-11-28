from itertools import combinations

import ezr


def fix(train, car, target, allowed_changes):
    """Find a low-cost feature change and a target-meeting car in stock."""
    features = ("Clndrs", "Volume", "Model", "origin")
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    goals = tuple(target)

    def meets(values):
        return all(
            value >= target[goal] if goal.endswith("+") else value <= target[goal]
            for goal, value in zip(goals, values)
        )

    table = ezr.Tbl([list(features)] + [
        [row[name] for name in features] for row in train
    ])
    original = tuple(car[name] for name in features)
    observed = [tuple(row) for row in table.rows]
    lows = tuple(min(values) for values in zip(*observed))
    highs = tuple(max(values) for values in zip(*observed))
    spans = tuple(high - low for low, high in zip(lows, highs))
    goal_values = [tuple(row[goal] for goal in goals) for row in train]
    successful = [meets(values) for values in goal_values]

    def similarity_gap(values):
        return sum(
            abs(value - old) / span if span else float(value != old)
            for value, old, span in zip(values[:3], original[:3], spans[:3])
        ) + (values[3] != original[3])

    alternatives = (
        (similarity_gap(values), row["car_id"])
        for row, values, success in zip(train, observed, successful)
        if success
    )
    closest = min(alternatives, default=None)
    if closest is not None:
        result["alternative_id"] = closest[1]

    mutable = tuple(
        index for index, name in enumerate(features) if name in allowed_changes
    )
    if not mutable:
        return result

    # Test observed feature combinations and partial edits drawn from them.
    candidates = set()
    for values in set(observed):
        different = [index for index in mutable if values[index] != original[index]]
        for size in range(1, len(different) + 1):
            for indices in combinations(different, size):
                candidate = list(original)
                for index in indices:
                    candidate[index] = values[index]
                candidates.add(tuple(candidate))

    def change_rank(values):
        changed = [index for index in mutable if values[index] != original[index]]
        cost = sum(
            allowed_changes[features[index]]
            * abs(values[index] - original[index])
            / (spans[index] or 1)
            for index in changed
        )
        return cost, len(changed), values

    exact = dict.fromkeys(observed, False)
    for values, success in zip(observed, successful):
        exact[values] |= success

    def normalized(values):
        return tuple(ezr.norm(col, value) for col, value in zip(table.x, values))

    vectors = [normalized(values) for values in observed]

    def predicts_success(values):
        if values in exact:
            return exact[values]

        cylinders, volume, model, origin = normalized(values)
        distances = [
            0.6 * (cylinders - c) ** 2
            + 2.0 * (volume - v) ** 2
            + 1.5 * (model - m) ** 2
            + 0.15 * (origin != o)
            for c, v, m, o in vectors
        ]
        cutoff = sorted(distances)[min(4, len(distances) - 1)]
        totals = [0.0] * len(goals)
        total_weight = 0.0
        for distance, outcomes in zip(distances, goal_values):
            if distance <= cutoff:
                weight = 1.0 / (0.01 + distance)
                total_weight += weight
                for index, outcome in enumerate(outcomes):
                    totals[index] += weight * outcome

        return meets(total / total_weight for total in totals)

    for values in sorted(candidates, key=change_rank):
        if predicts_success(values):
            result["changes"] = {
                features[index]: values[index]
                for index in mutable
                if values[index] != original[index]
            }
            break

    return result
