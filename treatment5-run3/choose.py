import ezr


def choose(train, candidates, budget, objective, oracle):
    """Use measured goal distances to select a test-driven candidate."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget <= 0 or not candidates:
        raise ValueError("selection requires a candidate and a positive budget")

    features = ("Clndrs", "Volume", "Model", "origin")
    goals = ("Lbs-", "Acc+", "Mpg+")
    feature_weights = (0.35, 1.2, 0.9, 0.25)
    direction = 1 if objective == "best" else -1

    def feature_row(car):
        return ["?" if car[name] is None else car[name] for name in features]

    training_features = [feature_row(car) for car in train]
    pending = {car["car_id"]: feature_row(car) for car in candidates}
    feature_table = ezr.Tbl([list(features), *training_features, *pending.values()])
    goal_table = ezr.Tbl([list(goals), *[[car[name] for name in goals] for car in train]])
    observations = [
        (row, direction * ezr.ydist(goal_table, goal_row))
        for row, goal_row in zip(training_features, goal_table.rows)
    ]
    measured = {}

    def priority(query):
        """Favor promising neighborhoods with some allowance for their spread."""
        neighbors = []
        for row, score in observations:
            distance = sum(
                weight * ezr.gap(col, query[col.at], row[col.at]) ** 2
                for col, weight in zip(feature_table.x, feature_weights)
            )
            neighbors.append((distance, score))

        if not neighbors:
            return 0.0

        neighbors.sort(key=lambda pair: pair[0])
        cutoff = neighbors[min(7, len(neighbors) - 1)][0]
        total_weight = weighted_score = weighted_square = 0.0
        for distance, score in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (0.01 + distance)
            total_weight += weight
            weighted_score += weight * score
            weighted_square += weight * score * score

        mean = weighted_score / total_weight
        spread = max(0.0, weighted_square / total_weight - mean * mean) ** 0.5
        return mean - 0.25 * spread

    for _ in range(min(budget, len(pending))):
        car_id = min(pending, key=lambda key: (priority(pending[key]), key))
        row = pending.pop(car_id)
        result = oracle(car_id)
        goal_row = [result[name] for name in goals]
        measured[car_id] = (row, goal_row)

        if train:
            observations.append((row, direction * ezr.ydist(goal_table, goal_row)))
        else:
            # With no training goals, keep scores on the same scale as it changes.
            ezr.addRow(goal_table, goal_row)
            observations = [
                (known_row, direction * ezr.ydist(goal_table, known_goals))
                for known_row, known_goals in measured.values()
            ]

    selected_id = min(
        measured,
        key=lambda key: (direction * ezr.ydist(goal_table, measured[key][1]), key),
    )
    return {"selected_id": selected_id, "inspected_ids": list(measured)}
