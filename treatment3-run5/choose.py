from random import randrange

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def choose(train, candidates, budget, objective, oracle):
    """Rank candidates by predicted goal quality and select by measured goals."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if not candidates or budget <= 0:
        raise ValueError("selection requires a candidate and at least one test drive")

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

    goals = ("Lbs-", "Acc+", "Mpg+")
    training_goals = np.asarray(
        [[car[goal] for goal in goals] for car in train], dtype=float
    ).reshape(-1, len(goals))
    if train:
        lows = training_goals.min(axis=0)
        highs = training_goals.max(axis=0)
    else:
        lows = highs = np.zeros(len(goals))

    active_goals = highs > lows
    ideal = np.where(active_goals, [lows[0], highs[1], highs[2]], 0.0)
    spans = np.where(active_goals, highs - lows, 1.0)

    def squared_gaps(values):
        gaps = (values - ideal) / spans
        return np.where(active_goals, gaps ** 2, 0.0)

    direction = 1 if objective == "best" else -1
    limit = min(budget, len(candidates))
    ranked = list(candidates)
    if limit < len(candidates) and len(train) >= 2 and active_goals.any():
        training_features = [features(car) for car in train]
        candidate_features = [features(car) for car in candidates]
        training_gaps = squared_gaps(training_goals)

        def predict(target):
            model = GradientBoostingRegressor(
                n_estimators=180,
                learning_rate=0.04,
                max_depth=3,
                min_samples_leaf=min(5, max(1, len(train) // 4)),
                random_state=randrange(2**32),
            )
            model.fit(training_features, target)
            return model.predict(candidate_features)

        # Blend a model of overall quality with models of each goal's
        # contribution. Both estimate the same measured score.
        overall = predict(training_gaps.sum(axis=1))
        by_goal = np.zeros(len(candidates))
        for index in np.flatnonzero(active_goals):
            by_goal += predict(training_gaps[:, index])
        predicted = (overall + by_goal) / 2
        ranked = [
            candidates[index]
            for index in sorted(
                range(len(candidates)),
                key=lambda index: (
                    direction * predicted[index],
                    direction * candidates[index]["car_id"],
                ),
            )
        ]

    inspected_ids = []
    selected_key = None
    for car in ranked[:limit]:
        car_id = int(car["car_id"])
        measured = oracle(car_id)
        inspected_ids.append(car_id)
        values = np.asarray([measured[goal] for goal in goals], dtype=float)
        score = float(squared_gaps(values).sum())
        key = (direction * score, direction * car_id)
        if selected_key is None or key < selected_key:
            selected_key = key
            selected_id = car_id

    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
