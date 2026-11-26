import random

from sklearn.ensemble import GradientBoostingRegressor


def choose(train, candidates, budget, objective, oracle):
    """Use predicted goal scores to prioritize test drives, then rank measured cars."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget <= 0 or not candidates:
        raise ValueError("choose requires a candidate and at least one test drive")

    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            *(int(car["origin"] == origin) for origin in (1, 2, 3)),
        ]

    def goal_scales(cars):
        scales = []
        for column in ("Lbs-", "Acc+", "Mpg+"):
            values = [car[column] for car in cars]
            low, high = min(values), max(values)
            if high > low:
                ideal = low if column.endswith("-") else high
                scales.append((column, ideal, high - low))
        return scales

    def score(car, scales):
        return sum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in scales
        )

    direction = 1 if objective == "best" else -1
    scales = goal_scales(train) if train else []
    reference_features = [features(car) for car in train]
    remaining = {car["car_id"]: features(car) for car in candidates}
    inspected_ids = []
    measurements = []

    for _ in range(min(budget, len(remaining))):
        candidate_ids = sorted(remaining)
        car_id = candidate_ids[0]

        # When every remaining car fits in the budget, predictions cannot
        # improve the final selection.
        if len(remaining) > budget - len(inspected_ids):
            fit_scales = scales if train else (
                goal_scales(measurements) if measurements else []
            )
            targets = [score(car, fit_scales) for car in train]
            targets.extend(score(car, fit_scales) for car in measurements)
            if targets and min(targets) < max(targets):
                model = GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.05,
                    max_depth=3,
                    min_samples_leaf=min(5, max(1, len(targets) // 20)),
                    random_state=random.getrandbits(32),
                )
                model.fit(reference_features, targets)
                predictions = model.predict(
                    [remaining[candidate_id] for candidate_id in candidate_ids]
                )
                car_id = min(
                    zip(candidate_ids, predictions),
                    key=lambda entry: (direction * entry[1], entry[0]),
                )[0]

        measurements.append(oracle(car_id).copy())
        inspected_ids.append(car_id)
        reference_features.append(remaining.pop(car_id))

    if not train:
        scales = goal_scales(measurements)
    selected_id, _ = min(
        zip(inspected_ids, measurements),
        key=lambda entry: (direction * score(entry[1], scales), entry[0]),
    )
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
