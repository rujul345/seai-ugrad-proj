from math import sqrt

import ezr


def choose(train, candidates, budget, objective, oracle):
    """Use past and measured goals to prioritize test drives."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("choose requires a candidate and at least one test drive")

    features = ("Clndrs", "Volume", "Model", "origin")
    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "worst" else -1

    def feature_row(car):
        return [car[name] if car[name] is not None else "?" for name in features]

    training_features = [feature_row(car) for car in train]
    pending = {car["car_id"]: feature_row(car) for car in candidates}
    feature_table = ezr.Tbl([list(features), *training_features, *pending.values()])
    training_goals = [[car[name] for name in goals] for car in train]
    goal_table = ezr.Tbl([list(goals), *training_goals]) if train else None

    # Cars from different origins can still be close on the numeric inputs.
    def distance_squared(left, right):
        return sum(
            weight * ezr.gap(column, left[column.at], right[column.at]) ** 2
            for column, weight in zip(feature_table.x, (1, 1, 1, 0.15))
        )

    def priority(neighbors):
        neighbors = sorted(neighbors)
        cutoff = neighbors[min(11, len(neighbors) - 1)][0]
        total_weight = total = total_squared = 0.0
        for distance, score in neighbors:
            if distance > cutoff:
                break
            weight = 1 / (distance + 0.001)
            total_weight += weight
            total += weight * score
            total_squared += weight * score * score
        mean = total / total_weight
        spread = sqrt(max(0.0, total_squared / total_weight - mean * mean))
        return mean + 0.35 * spread

    inspected = []
    measured_goals = {}
    training_scores = [
        direction * ezr.ydist(goal_table, row) for row in training_goals
    ]
    neighbors_by_id = {
        car_id: [
            (distance_squared(row, example), score)
            for example, score in zip(training_features, training_scores)
        ]
        for car_id, row in pending.items()
    }

    for _ in range(min(budget, len(pending))):
        if train:
            car_id = max(pending, key=lambda i: (priority(neighbors_by_id[i]), -i))
        else:
            car_id = min(pending)

        row = pending.pop(car_id)
        measured = oracle(car_id)
        goal_row = [measured[name] for name in goals]
        inspected.append(car_id)
        measured_goals[car_id] = goal_row

        if train:
            score = direction * ezr.ydist(goal_table, goal_row)
            for other_id, other_row in pending.items():
                neighbors_by_id[other_id].append(
                    (distance_squared(row, other_row), score)
                )

    if goal_table is None:
        goal_table = ezr.Tbl([list(goals), *measured_goals.values()])

    selected_id = max(
        inspected,
        key=lambda i: (direction * ezr.ydist(goal_table, measured_goals[i]), -i),
    )
    return {"selected_id": selected_id, "inspected_ids": inspected}
