import ezr


def choose(train, candidates, budget, objective, oracle):
    """Test-drive promising candidates and return the best measured match."""
    if budget <= 0 or not candidates:
        raise ValueError("choose requires a candidate and at least one test drive")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_weights = (0.5, 2.0, 1.5, 0.25)
    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "worst" else -1

    def feature_row(car):
        return [car[name] if car[name] is not None else "?" for name in features]

    feature_table = ezr.Tbl([
        list(features),
        *(feature_row(car) for car in train or candidates),
    ])
    training_goals = [[car[name] for name in goals] for car in train]
    goal_table = ezr.Tbl([list(goals), *training_goals])

    def utility(row):
        return direction * ezr.ydist(goal_table, row)

    def distance_squared(left, right):
        return sum(
            weight * ezr.gap(column, a, b) ** 2
            for column, weight, a, b in zip(
                feature_table.x, feature_weights, left, right
            )
        )

    training_scores = [utility(row) for row in training_goals]
    remaining = {car["car_id"]: feature_row(car) for car in candidates}
    estimates = {}
    for car_id, row in remaining.items():
        if training_scores:
            neighbors = sorted(
                (distance_squared(row, example), score)
                for example, score in zip(feature_table.rows, training_scores)
            )
            cutoff = neighbors[min(8, len(neighbors) - 1)][0]
            weight_sum = score_sum = square_sum = 0.0
            for distance, score in neighbors:
                if distance > cutoff:
                    break
                weight = 1.0 / (0.01 + distance)
                weight_sum += weight
                score_sum += weight * score
                square_sum += weight * score * score
            mean = score_sum / weight_sum
            spread = max(0.0, square_sum / weight_sum - mean * mean) ** 0.5
            estimates[car_id] = mean, spread

    inspected = []
    measured = {}
    correction = dict.fromkeys(remaining, 0.0)
    evidence = dict.fromkeys(remaining, 0.0)
    nearest_drive = dict.fromkeys(remaining, float("inf"))

    def priority(car_id):
        if not training_scores:
            return nearest_drive[car_id], -car_id
        mean, spread = estimates[car_id]
        support = 1.0 + evidence[car_id]
        return (
            mean + correction[car_id] / support
            + 0.6 * spread / support ** 0.5,
            -car_id,
        )

    for _ in range(min(budget, len(remaining))):
        car_id = max(remaining, key=priority)
        row = remaining.pop(car_id)
        result = oracle(car_id)
        inspected.append(car_id)
        measured[car_id] = [result[name] for name in goals]

        if training_scores:
            residual = utility(measured[car_id]) - estimates[car_id][0]
        for other_id, other_row in remaining.items():
            distance = distance_squared(row, other_row)
            if training_scores:
                weight = (0.02 / (0.02 + distance)) ** 2
                correction[other_id] += weight * residual
                evidence[other_id] += weight
            else:
                nearest_drive[other_id] = min(nearest_drive[other_id], distance)

    if not training_scores:
        goal_table = ezr.Tbl([list(goals), *measured.values()])

    selected = max(
        inspected, key=lambda car_id: (utility(measured[car_id]), -car_id)
    )
    return {"selected_id": selected, "inspected_ids": inspected}
