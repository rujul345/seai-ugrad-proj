import math

from sklearn.ensemble import GradientBoostingRegressor


def choose(train, candidates, budget, objective, oracle):
    """Select the best or worst measured car within the test-drive budget."""
    limit = min(budget, len(candidates))
    if limit <= 0:
        raise ValueError("Choosing a car requires a candidate and a positive budget.")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    worst = objective == "worst"
    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))

    def goal_bounds(cars):
        bounds = []
        for name, maximize in goals:
            values = [car[name] for car in cars]
            low, high = min(values), max(values)
            if high > low:
                bounds.append((name, high if maximize else low, high - low))
        return bounds

    def distance(car, bounds):
        return math.fsum(
            ((car[name] - ideal) / span) ** 2
            for name, ideal, span in bounds
        )

    def rank(score, car_id):
        return (-score, -car_id) if worst else (score, car_id)

    bounds = goal_bounds(train) if train else []
    ordered = candidates
    if bounds and limit < len(candidates):
        numeric = ("Clndrs", "Volume", "Model")
        defaults = []
        for name in numeric:
            values = sorted(car[name] for car in train if car[name] is not None)
            defaults.append(values[len(values) // 2] if values else 0)

        def features(car):
            values = [
                car[name] if car[name] is not None else default
                for name, default in zip(numeric, defaults)
            ]
            return values + [car["origin"] == origin for origin in (1, 2, 3)]

        # Learn the same aggregate goal score used to compare measured cars.
        model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.04,
            max_depth=2,
            min_samples_leaf=5,
        )
        model.fit(
            [features(car) for car in train],
            [distance(car, bounds) for car in train],
        )
        predictions = model.predict([features(car) for car in candidates])
        ordered = sorted(
            range(len(candidates)),
            key=lambda index: rank(predictions[index], candidates[index]["car_id"]),
        )
        ordered = [candidates[index] for index in ordered]

    inspected = []
    measurements = []
    for car in ordered[:limit]:
        car_id = car["car_id"]
        measured = oracle(car_id)
        inspected.append(car_id)
        measurements.append(measured)

        # Zero is the smallest possible distance under the training bounds.
        if train and not worst and distance(measured, bounds) == 0:
            return {"selected_id": car_id, "inspected_ids": inspected}

    if not train:
        bounds = goal_bounds(measurements)

    selected_id, _ = min(
        zip(inspected, measurements),
        key=lambda item: rank(distance(item[1], bounds), item[0]),
    )
    return {"selected_id": selected_id, "inspected_ids": inspected}
