import ezr


def choose(train, candidates, budget, objective, oracle):
    """Use measured goal distance to select a car within the test-drive budget."""
    if budget <= 0 or not candidates:
        raise ValueError("Selecting a car requires a candidate and a test drive.")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    features = ["Clndrs", "Volume", "Model", "origin"]
    goals = ["Lbs-", "Acc+", "Mpg+"]
    direction = 1 if objective == "best" else -1

    def feature_row(car):
        return ["?" if car[name] is None else car[name] for name in features]

    train_features = [feature_row(car) for car in train]
    train_goals = [[car[name] for name in goals] for car in train]
    remaining = {car["car_id"]: feature_row(car) for car in candidates}
    feature_table = ezr.Tbl([features] + train_features + list(remaining.values()))
    goal_table = ezr.Tbl([goals] + train_goals)
    inspected_ids = []
    measured_goals = []

    def distance(left, right):
        # Keep origin informative without letting a mismatch dominate engine size.
        weights = (1.0, 2.0, 1.0, 0.15)
        return sum(
            weight * ezr.gap(column, a, b) ** 2
            for weight, column, a, b in zip(weights, feature_table.x, left, right)
        ) / sum(weights)

    known_features = dict(enumerate(train_features))
    candidate_distances = {
        car_id: [distance(row, known) for known in train_features]
        for car_id, row in remaining.items()
    }

    def predict(car_id, scores):
        neighbors = sorted(zip(candidate_distances[car_id], scores))
        cutoff = neighbors[min(6, len(neighbors) - 1)][0]
        total = 0.0
        total_weight = 0.0
        for squared_distance, score in neighbors:
            if squared_distance > cutoff:
                break
            weight = 1.0 / (squared_distance + 0.05 ** 2)
            total += weight * score
            total_weight += weight
        return total / total_weight

    scores = [direction * ezr.ydist(goal_table, row) for row in train_goals]
    for _ in range(min(budget, len(remaining))):
        if scores:
            car_id = min(remaining, key=lambda key: (predict(key, scores), key))
        else:
            # With no measurements, start at the relevant end of the size range.
            volume = feature_table.x[1]

            def initial_priority(key):
                value = remaining[key][1]
                scaled = 0.5 if value == "?" else ezr.norm(volume, value)
                return direction * scaled, key

            car_id = min(remaining, key=initial_priority)

        row = remaining.pop(car_id)
        measured = oracle(car_id)
        goal_row = [measured[name] for name in goals]
        inspected_ids.append(car_id)
        measured_goals.append(goal_row)
        if train:
            scores.append(direction * ezr.ydist(goal_table, goal_row))
        else:
            ezr.addRow(goal_table, goal_row)
            scores = [
                direction * ezr.ydist(goal_table, known)
                for known in measured_goals
            ]

        for other_id, other_row in remaining.items():
            candidate_distances[other_id].append(distance(other_row, row))

    inspected_scores = scores[len(known_features):]
    selected_id = min(zip(inspected_scores, inspected_ids))[1]
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
