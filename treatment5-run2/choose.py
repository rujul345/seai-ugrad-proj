import ezr


def choose(train, candidates, budget, objective, oracle):
    """Prioritize likely extremes and select the best measured match."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget <= 0 or not candidates:
        raise ValueError("choose requires at least one candidate and test drive")

    features = ["Clndrs", "Volume", "Model", "origin"]
    goals = ["Lbs-", "Acc+", "Mpg+"]
    feature_weights = (0.5, 2.0, 1.5, 0.15)
    direction = 1 if objective == "best" else -1

    def feature_row(car):
        return ["?" if car[name] is None else car[name] for name in features]

    def goal_row(car):
        return [car[name] for name in goals]

    labeled_features = [feature_row(car) for car in train]
    labeled_goals = [goal_row(car) for car in train]
    remaining = {car["car_id"]: feature_row(car) for car in candidates}
    feature_table = ezr.Tbl(
        [features] + labeled_features + list(remaining.values())
    )
    goal_table = ezr.Tbl([goals] + labeled_goals)

    def cost(values):
        return direction * ezr.ydist(goal_table, values)

    def priority(query, observations):
        neighbors = []
        for row, score in observations:
            distance = sum(
                weight * ezr.gap(column, query[column.at], row[column.at]) ** 2
                for column, weight in zip(feature_table.x, feature_weights)
            )
            neighbors.append((distance, score))

        neighbors.sort(key=lambda pair: pair[0])
        cutoff = neighbors[min(8, len(neighbors) - 1)][0]
        nearby = [
            (1 / (0.005 + distance), score)
            for distance, score in neighbors
            if distance <= cutoff
        ]
        total_weight = sum(weight for weight, _ in nearby)
        mean = sum(weight * score for weight, score in nearby) / total_weight
        variance = (
            sum(weight * (score - mean) ** 2 for weight, score in nearby)
            / total_weight
        )
        # Favor promising neighborhoods with room for an unusually good result
        # in the requested direction, including sparsely sampled neighborhoods.
        return mean - 0.5 * variance**0.5 - 0.1 * neighbors[0][0]**0.5

    inspected = []
    measured = {}
    for _ in range(min(budget, len(remaining))):
        observations = [
            (row, cost(values))
            for row, values in zip(labeled_features, labeled_goals)
        ]
        if observations:
            car_id = min(
                remaining,
                key=lambda car_id: (
                    priority(remaining[car_id], observations),
                    car_id,
                ),
            )
        else:
            car_id = min(remaining)

        values = goal_row(oracle(car_id))
        inspected.append(car_id)
        measured[car_id] = values
        labeled_features.append(remaining.pop(car_id))
        labeled_goals.append(values)
        if not train:
            ezr.addRow(goal_table, values)

    selected = min(inspected, key=lambda car_id: (cost(measured[car_id]), car_id))
    return {"selected_id": selected, "inspected_ids": inspected}
