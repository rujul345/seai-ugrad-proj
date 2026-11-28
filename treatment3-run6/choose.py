import random

from sklearn.ensemble import GradientBoostingRegressor


def choose(train, candidates, budget, objective, oracle):
    """Inspect promising candidates and select one using its measured goals."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("choose requires a candidate and at least one test drive")

    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            car["origin"] == 1,
            car["origin"] == 2,
            car["origin"] == 3,
        ]

    def goal_bounds(rows):
        bounds = []
        for name, maximize in (("Lbs-", False), ("Acc+", True), ("Mpg+", True)):
            low = min(row[name] for row in rows)
            high = max(row[name] for row in rows)
            if high > low:
                bounds.append((name, high if maximize else low, high - low))
        return bounds

    def distance_squared(row, bounds):
        return sum(
            ((row[name] - ideal) / span) ** 2
            for name, ideal, span in bounds
        )

    direction = 1 if objective == "best" else -1
    bounds = goal_bounds(train) if train else []
    if len(train) >= 2 and bounds and budget < len(candidates):
        # Predict the same overall score used to compare measured candidates.
        model = GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=min(5, max(1, len(train) // 10)),
            random_state=random.randrange(2**32),
        )
        model.fit(
            [features(car) for car in train],
            [distance_squared(car, bounds) for car in train],
        )
        predictions = model.predict([features(car) for car in candidates])
        ranked = sorted(
            zip(predictions, candidates),
            key=lambda pair: (direction * pair[0], pair[1]["car_id"]),
        )
        ordered = [car for _, car in ranked]
    else:
        ordered = sorted(candidates, key=lambda car: car["car_id"])

    inspected_ids = []
    measured = []
    for car in ordered[:budget]:
        car_id = int(car["car_id"])
        goals = oracle(car_id)
        inspected_ids.append(car_id)
        measured.append(goals)
        if objective == "best" and bounds and distance_squared(goals, bounds) == 0:
            return {"selected_id": car_id, "inspected_ids": inspected_ids}

    if not train:
        bounds = goal_bounds(measured)
    selected_id, _ = min(
        zip(inspected_ids, measured),
        key=lambda pair: (direction * distance_squared(pair[1], bounds), pair[0]),
    )
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
