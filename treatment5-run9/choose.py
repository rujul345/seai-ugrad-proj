import ezr


def choose(train, candidates, budget, objective, oracle):
    """Use up to budget test drives and return the best measured match."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("choosing a car requires a candidate and a test drive")

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_weights = (0.5, 2.0, 1.0, 0.1)
    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1

    def feature_row(car):
        return ["?" if car[name] is None else car[name] for name in features]

    remaining = {car["car_id"]: feature_row(car) for car in candidates}
    known_features = [feature_row(car) for car in train]
    known_goals = [[car[name] for name in goals] for car in train]

    feature_table = ezr.Tbl([
        list(features), *known_features, *remaining.values()
    ])
    goal_table = ezr.Tbl([list(goals), *known_goals])
    scores = [direction * ezr.ydist(goal_table, row) for row in known_goals]

    def distance_squared(left, right):
        return sum(
            weight * ezr.gap(col, left[col.at], right[col.at]) ** 2
            for col, weight in zip(feature_table.x, feature_weights)
        )

    distances = {
        car_id: [distance_squared(row, known) for known in known_features]
        for car_id, row in remaining.items()
    }

    def priority(car_id):
        neighbors = sorted(zip(distances[car_id], scores))
        if not neighbors:
            return 0.0, car_id

        cutoff = neighbors[min(11, len(neighbors) - 1)][0]
        total_weight = total = total_squared = 0.0
        for distance, score in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (distance + 0.0025)
            total_weight += weight
            total += weight * score
            total_squared += weight * score * score

        mean = total / total_weight
        spread = max(0.0, total_squared / total_weight - mean * mean) ** 0.5
        return mean - 0.35 * spread, car_id

    inspected_ids = []
    measured_goals = []
    for _ in range(min(budget, len(remaining))):
        car_id = min(remaining, key=priority)
        row = remaining.pop(car_id)
        del distances[car_id]

        measured = oracle(car_id)
        goal_row = [measured[name] for name in goals]
        inspected_ids.append(car_id)
        measured_goals.append(goal_row)

        if train:
            scores.append(direction * ezr.ydist(goal_table, goal_row))
        else:
            ezr.addRow(goal_table, goal_row)
            scores = [
                direction * ezr.ydist(goal_table, measured_row)
                for measured_row in measured_goals
            ]

        for other_id, other_row in remaining.items():
            distances[other_id].append(distance_squared(other_row, row))

    _, selected_id = min(
        (direction * ezr.ydist(goal_table, row), car_id)
        for car_id, row in zip(inspected_ids, measured_goals)
    )
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
