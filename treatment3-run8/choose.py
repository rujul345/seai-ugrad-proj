from random import randrange

from sklearn.ensemble import GradientBoostingRegressor


def choose(train, candidates, budget, objective, oracle):
    """Use up to budget test drives and return the measured overall extreme."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget <= 0 or not candidates:
        raise ValueError("selecting a car requires a candidate and a test drive")

    def features(car):
        origin = car["origin"]
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            int(origin == 1),
            int(origin == 2),
            int(origin == 3),
        ]

    def goal_scales(rows):
        scales = []
        for goal in ("Lbs-", "Acc+", "Mpg+"):
            values = [row[goal] for row in rows]
            low, high = min(values), max(values)
            if high > low:
                ideal = low if goal.endswith("-") else high
                scales.append((goal, ideal, high - low))
        return scales

    def distance_squared(goals, scales):
        return sum(
            ((goals[goal] - ideal) / span) ** 2
            for goal, ideal, span in scales
        )

    pick = min if objective == "best" else max
    training_scales = goal_scales(train) if train else []
    known_features = [features(car) for car in train]
    known_goals = list(train)
    remaining = {car["car_id"]: features(car) for car in candidates}
    inspected_ids = []
    measured_goals = []
    model = None
    next_refit = 0
    limit = min(budget, len(remaining))

    while len(inspected_ids) < limit:
        ids = list(remaining)
        inspected_count = len(inspected_ids)
        if inspected_count == next_refit:
            # Refit more frequently early on, when each drive adds the most data.
            next_refit = max(1, 2 * inspected_count)
            scales = training_scales
            if not train and known_goals:
                scales = goal_scales(known_goals)
            scores = [distance_squared(goals, scales) for goals in known_goals]
            if scores and min(scores) < max(scores):
                model = GradientBoostingRegressor(
                    n_estimators=120,
                    learning_rate=0.05,
                    max_depth=2,
                    min_samples_leaf=min(5, max(1, len(scores) // 10)),
                    random_state=randrange(2**32),
                )
                model.fit(known_features, scores)

        if model is not None:
            predictions = model.predict([remaining[car_id] for car_id in ids])
            _, car_id = pick(zip(predictions, ids))
        else:
            # Engine size is a proxy for weight and fuel economy before fitting.
            car_id = pick(ids, key=lambda car_id: (remaining[car_id][1], car_id))

        goals = oracle(car_id)
        inspected_ids.append(car_id)
        measured_goals.append(goals)
        known_features.append(remaining.pop(car_id))
        known_goals.append(goals)

    scales = training_scales if train else goal_scales(measured_goals)
    _, selected_id = pick(
        (distance_squared(goals, scales), car_id)
        for car_id, goals in zip(inspected_ids, measured_goals)
    )
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
