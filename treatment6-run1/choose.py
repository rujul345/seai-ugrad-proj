from itertools import chain
from math import sqrt

import ezr


def choose(train, candidates, budget, objective, oracle):
    """Use known cars to prioritize test drives and select by measured goals."""
    if budget < 1 or not candidates:
        raise ValueError("Choosing a car requires a candidate and one test drive.")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    features = ("Clndrs", "Volume", "Model", "origin")
    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1

    def feature_row(car):
        return [car[name] if car[name] is not None else "?" for name in features]

    def goal_row(car):
        return [car[name] for name in goals]

    # Compare every measured car on the same scale when training data exists.
    goal_table = ezr.Tbl(chain([goals], map(goal_row, train)))
    feature_table = ezr.Tbl(chain(
        [features], map(feature_row, chain(train, candidates))
    ))

    def score(row):
        return direction * ezr.ydist(goal_table, row)

    first_candidate = len(train)
    pending = {
        car["car_id"]: first_candidate + index
        for index, car in enumerate(candidates)
    }
    neighbors = {}
    for car_id, index in pending.items():
        row = feature_table.rows[index]
        neighbors[car_id] = sorted(
            (ezr.xdist(feature_table, row, other), other_index)
            for other_index, other in enumerate(feature_table.rows)
            if other_index != index
        )

    measured = {index: goal_row(car) for index, car in enumerate(train)}
    scores = {index: score(row) for index, row in measured.items()}
    inspected_ids = []
    inspected_indices = []

    def priority(car_id):
        if not scores:
            return 0.0

        # Favor strong local scores, with some allowance for promising outliers.
        weight_sum = weighted_score = weighted_square = 0.0
        count = 0
        cutoff = float("inf")
        for distance, index in neighbors[car_id]:
            if distance > cutoff:
                break
            if index not in scores:
                continue
            value = scores[index]
            weight = 1 / (distance + 0.05) ** 2
            weight_sum += weight
            weighted_score += weight * value
            weighted_square += weight * value * value
            count += 1
            if count == 7:
                cutoff = distance

        mean = weighted_score / weight_sum
        spread = sqrt(max(0.0, weighted_square / weight_sum - mean * mean))
        return mean - 0.5 * spread

    for _ in range(min(budget, len(pending))):
        car_id = min(pending, key=priority)
        index = pending.pop(car_id)
        measured[index] = goal_row(oracle(car_id))
        inspected_ids.append(car_id)
        inspected_indices.append(index)

        if train:
            scores[index] = score(measured[index])
        else:
            goal_table = ezr.Tbl(chain([goals], measured.values()))
            scores = {known: score(row) for known, row in measured.items()}

    selected = min(
        range(len(inspected_ids)),
        key=lambda position: scores[inspected_indices[position]],
    )
    return {"selected_id": inspected_ids[selected], "inspected_ids": inspected_ids}
