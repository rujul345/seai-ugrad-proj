import ezr


def choose(train, candidates, budget, objective, oracle):
    """Use nearby labeled cars to prioritize test drives, then compare measured goals."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget <= 0 or not candidates:
        raise ValueError("selection requires a candidate and at least one test drive")

    features = ["Clndrs", "Volume", "Model", "origin"]
    goals = ["Lbs-", "Acc+", "Mpg+"]
    feature_weights = (0.5, 2.0, 1.0, 0.08)
    direction = 1 if objective == "best" else -1

    def feature_row(car):
        return [car[name] if car[name] is not None else "?" for name in features]

    training_rows = [
        feature_row(car) + [car[name] for name in goals] for car in train
    ]
    pending = {car["car_id"]: feature_row(car) for car in candidates}

    # Fit feature scales using all the inputs available before any test drives.
    feature_table = ezr.Tbl(
        [features] + [row[:len(features)] for row in training_rows]
        + list(pending.values())
    )
    goal_table = ezr.Tbl([features + goals] + training_rows)
    observed = []
    inspected_ids = []
    labeled = [(row, direction * ezr.ydist(goal_table, row)) for row in training_rows]

    def priority(row):
        neighbors = []
        for example, score in labeled:
            distance = sum(
                weight * ezr.gap(col, row[col.at], example[col.at]) ** 2
                for col, weight in zip(feature_table.x, feature_weights)
            )
            neighbors.append((distance, score))

        if not neighbors:
            return 0.0

        neighbors.sort(key=lambda item: item[0])
        cutoff = neighbors[min(7, len(neighbors) - 1)][0]
        weighted_score = total_weight = 0.0
        for distance, score in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (0.01 + distance)
            weighted_score += weight * score
            total_weight += weight

        # Give nearby predictions a slight preference for less explored inputs.
        return weighted_score / total_weight - 0.05 * min(neighbors[0][0], 1.0)

    for _ in range(min(budget, len(pending))):
        car_id = min(pending, key=lambda key: priority(pending[key]))
        row = pending.pop(car_id)
        measured = oracle(car_id)
        row = row + [measured[name] for name in goals]
        inspected_ids.append(car_id)
        observed.append(row)

        if train:
            labeled.append((row, direction * ezr.ydist(goal_table, row)))
        else:
            ezr.addRow(goal_table, row)
            labeled = [
                (example, direction * ezr.ydist(goal_table, example))
                for example in observed
            ]

    selected_id, _ = min(
        zip(inspected_ids, observed),
        key=lambda item: direction * ezr.ydist(goal_table, item[1]),
    )
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
