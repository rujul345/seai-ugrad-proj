import ezr


def choose(train, candidates, budget, objective, oracle):
    """Test-drive promising candidates and return the measured extreme."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    limit = min(budget, len(candidates))
    if limit < 1:
        raise ValueError("at least one candidate and one test drive are required")

    features = ("Clndrs", "Volume", "Model", "origin")
    goals = ("Lbs-", "Acc+", "Mpg+")
    weights = (0.6, 2.5, 1.0, 0.2)
    direction = 1 if objective == "best" else -1

    feature_table = ezr.Tbl(
        [list(features)]
        + [
            [car[name] if car[name] is not None else "?" for name in features]
            for cars in (train, candidates)
            for car in cars
        ]
    )
    goal_table = ezr.Tbl(
        [list(goals)] + [[car[name] for name in goals] for car in train]
    )

    vectors = [
        tuple(
            None if value == "?" else ezr.norm(col, value)
            for col, value in zip(feature_table.x, row)
        )
        for row in feature_table.rows
    ]

    def distance(left, right):
        squared_gap = 0.0
        total_weight = 0.0
        for index, (a, b, weight) in enumerate(zip(left, right, weights)):
            if a is None or b is None:
                continue
            gap = float(a != b) if index == 3 else a - b
            squared_gap += weight * gap * gap
            total_weight += weight
        return squared_gap / total_weight if total_weight else 1.0

    def score(row):
        return direction * ezr.ydist(goal_table, row)

    def predict(neighbors):
        if not neighbors:
            return 0.0

        weighted_score = 0.0
        total_weight = 0.0
        cutoff = neighbors[min(7, len(neighbors) - 1)][0]
        for gap, label_index in neighbors:
            if gap > cutoff:
                break
            weight = 1.0 / (0.01 + gap)
            weighted_score += weight * scores[label_index]
            total_weight += weight
        return weighted_score / total_weight

    train_count = len(train)
    scores = [score(row) for row in goal_table.rows]
    remaining = dict.fromkeys(range(len(candidates)))
    neighbors = {}
    if limit < len(candidates):
        for index in remaining:
            vector = vectors[train_count + index]
            neighbors[index] = sorted(
                (distance(vector, vectors[label_index]), label_index)
                for label_index in range(train_count)
            )

    inspected_ids = []
    measured_rows = []
    for _ in range(limit):
        index = (
            min(remaining, key=lambda i: predict(neighbors[i]))
            if neighbors
            else next(iter(remaining))
        )
        del remaining[index]
        car_id = candidates[index]["car_id"]
        measured = oracle(car_id)
        inspected_ids.append(car_id)
        row = [measured[name] for name in goals]
        measured_rows.append(row)

        label_index = train_count + len(measured_rows) - 1
        if train:
            scores.append(score(row))
        else:
            ezr.addRow(goal_table, row)
            scores = [score(measured_row) for measured_row in measured_rows]

        if neighbors and len(inspected_ids) < limit:
            vector = vectors[train_count + index]
            for other_index in remaining:
                gap = distance(vector, vectors[train_count + other_index])
                nearby = neighbors[other_index]
                nearby.append((gap, label_index))
                nearby.sort()

    winner = min(range(len(measured_rows)), key=lambda i: score(measured_rows[i]))
    return {"selected_id": inspected_ids[winner], "inspected_ids": inspected_ids}
