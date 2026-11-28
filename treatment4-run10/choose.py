from sklearn.ensemble import GradientBoostingRegressor

from guess import _features, guess


def choose(train, candidates, budget, objective, oracle):
    """Prioritize test drives using predicted goals and select using measured goals."""
    if not candidates or budget <= 0:
        raise ValueError("Choosing a car requires a candidate and a positive budget.")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1

    def goal_bounds(cars):
        return {
            goal: (min(car[goal] for car in cars), max(car[goal] for car in cars))
            for goal in goals
        }

    def rank(car, bounds):
        distance = 0.0
        for goal, (low, high) in bounds.items():
            if high > low:
                ideal = low if goal.endswith("-") else high
                distance += ((car[goal] - ideal) / (high - low)) ** 2
        return direction * distance, direction * car["car_id"]

    drive_count = min(budget, len(candidates))
    bounds = goal_bounds(train) if train else {}

    if len(train) > 1 and drive_count < len(candidates):
        train_features = [_features(car) for car in train]
        candidate_features = [_features(car) for car in candidates]
        predictions = [{"car_id": car["car_id"]} for car in candidates]

        for goal in goals:
            low, high = bounds[goal]
            if low == high:
                estimates = [low] * len(candidates)
            elif goal == "Mpg+":
                estimates = guess(train, candidates)["mpg"]
            else:
                model = GradientBoostingRegressor(
                    n_estimators=180,
                    learning_rate=0.04,
                    max_depth=2,
                    min_samples_leaf=3,
                    random_state=0,
                )
                model.fit(train_features, [car[goal] for car in train])
                estimates = model.predict(candidate_features).tolist()

            for car, estimate in zip(predictions, estimates):
                car[goal] = estimate

        drive_order = sorted(predictions, key=lambda car: rank(car, bounds))
    else:
        drive_order = candidates

    inspected_ids = []
    measured = []
    for car in drive_order[:drive_count]:
        car_id = car["car_id"]
        values = oracle(car_id)
        inspected_ids.append(car_id)
        measured.append({**values, "car_id": car_id})

    if len(train) < 2:
        bounds = goal_bounds([*train, *measured])

    selected = min(measured, key=lambda car: rank(car, bounds))
    return {"selected_id": selected["car_id"], "inspected_ids": inspected_ids}
