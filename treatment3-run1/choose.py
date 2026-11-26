import random

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def choose(train, candidates, budget, objective, oracle):
    """Use up to budget test drives and return the best or worst measured car."""
    if budget <= 0 or not candidates:
        raise ValueError("Choosing a car requires a candidate and a test drive")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1

    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            int(car["origin"] == 2),
            int(car["origin"] == 3),
        ]

    def goal_values(car):
        return [car[goal] for goal in goals]

    def distances(values, low, high):
        span = high - low
        gaps = (values - low) * [1, -1, -1]
        gaps[:, 1:] += span[1:]
        normalized = np.divide(
            gaps, span, out=np.zeros_like(gaps), where=span > 0
        )
        return np.linalg.norm(normalized, axis=1)

    cars = sorted(candidates, key=lambda car: car["car_id"])
    ids = [int(car["car_id"]) for car in cars]
    candidate_features = np.asarray([features(car) for car in cars], dtype=float)
    train_features = np.asarray([features(car) for car in train], dtype=float)

    if train:
        training_goals = np.asarray([goal_values(car) for car in train], dtype=float)
        low = training_goals.min(axis=0)
        high = training_goals.max(axis=0)
        target = direction * distances(training_goals, low, high)
        if np.ptp(target) > 0:
            trees = ExtraTreesRegressor(
                n_estimators=192,
                min_samples_leaf=2,
                random_state=random.randrange(2**32),
            )
            boosting = GradientBoostingRegressor(
                n_estimators=120,
                learning_rate=0.04,
                max_depth=2,
                min_samples_leaf=3,
                random_state=random.randrange(2**32),
            )
            trees.fit(train_features, target)
            boosting.fit(train_features, target)
            tree_scores = trees.predict(candidate_features)
            boosted_scores = boosting.predict(candidate_features)
            predicted = (tree_scores + boosted_scores) / 2
            uncertainty = np.abs(tree_scores - boosted_scores) / 2
        else:
            predicted = np.full(len(cars), target[0])
            uncertainty = np.zeros(len(cars))
    else:
        # Smaller engines and newer model years are a starting point for
        # finding light, economical cars when there are no measured examples.
        cylinders, volume, year = candidate_features[:, :3].T
        predicted = direction * (
            0.15 * (cylinders - 4) / 4
            + 0.60 * (volume - 100) / 350
            - 0.25 * (year - 70) / 12
        )
        uncertainty = np.zeros(len(cars))

    # Nearby cars can share prediction errors. Use feature similarity to
    # update the ranking after each measured result.
    scaled = candidate_features / [2, 60, 4, 2, 2]
    remaining = np.ones(len(cars), dtype=bool)
    residual_sum = np.zeros(len(cars))
    similarity_sum = np.zeros(len(cars))
    closest_similarity = np.zeros(len(cars))
    score_scale = max(float(np.ptp(predicted)), 0.1)
    inspected_ids = []
    measured_goals = []

    for _ in range(min(budget, len(cars))):
        correction = residual_sum / (2 + similarity_sum)
        priority = (
            predicted + correction - 0.35 * uncertainty
            + 0.03 * score_scale * closest_similarity
        )
        index = int(np.argmin(np.where(remaining, priority, np.inf)))
        car_id = ids[index]
        measured_goals.append(goal_values(oracle(car_id)))
        inspected_ids.append(car_id)
        remaining[index] = False

        similarity = np.exp(-0.5 * np.sum((scaled - scaled[index]) ** 2, axis=1))
        np.maximum(closest_similarity, similarity, out=closest_similarity)
        if train:
            measured = np.asarray([measured_goals[-1]], dtype=float)
            observed_score = direction * distances(measured, low, high)[0]
            residual_sum += similarity * (observed_score - predicted[index])
            similarity_sum += similarity

    measured = np.asarray(measured_goals, dtype=float)
    measured_low = measured.min(axis=0)
    measured_high = measured.max(axis=0)
    if train:
        measured_low = np.minimum(measured_low, low)
        measured_high = np.maximum(measured_high, high)

    scores = direction * distances(measured, measured_low, measured_high)
    winner = min(
        range(len(inspected_ids)),
        key=lambda index: (scores[index], direction * inspected_ids[index]),
    )
    return {"selected_id": inspected_ids[winner], "inspected_ids": inspected_ids}
