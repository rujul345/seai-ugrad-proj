import random

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def choose(train, candidates, budget, objective, oracle):
    """Use measured goals and a learned ranking to search for an extreme car."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("selection requires at least one candidate and test drive")

    goal_names = ("Lbs-", "Acc+", "Mpg+")
    drive_count = min(budget, len(candidates))
    candidate_ids = [int(car["car_id"]) for car in candidates]
    inspected_ids = []
    observed_goals = []
    inspected_rows = []
    available = list(range(len(candidates)))
    direction = -1 if objective == "best" else 1

    def goals_from(car):
        return [car[name] for name in goal_names]

    training_goals = np.asarray(
        [goals_from(car) for car in train], dtype=float
    ).reshape(-1, len(goal_names))

    def goal_scores(values, reference):
        low = reference.min(axis=0)
        high = reference.max(axis=0)
        span = high - low
        varying = span > 0
        ideal = np.array([low[0], high[1], high[2]])
        gaps = (values[:, varying] - ideal[varying]) / span[varying]
        return np.sum(gaps ** 2, axis=1)

    if drive_count < len(candidates):
        cars = list(train) + list(candidates)
        features = []
        for name in ("Clndrs", "Volume", "Model"):
            known = [car[name] for car in cars if car[name] is not None]
            fill = float(np.median(known)) if known else 0.0
            features.append(
                [fill if car[name] is None else car[name] for car in cars]
            )
        for origin in (1, 2, 3):
            features.append([int(car["origin"] == origin) for car in cars])
        features = np.asarray(features, dtype=float).T
        training_features = features[:len(train)]
        candidate_features = features[len(train):]

    for step in range(drive_count):
        if drive_count == len(candidates):
            index = available.pop()
        elif len(train) + step < 2:
            index = available.pop(random.randrange(len(available)))
        else:
            measured = np.asarray(observed_goals, dtype=float).reshape(
                -1, len(goal_names)
            )
            known_goals = np.concatenate((training_goals, measured))
            reference = training_goals if len(train) else known_goals
            utility = direction * goal_scores(known_goals, reference)
            known_features = np.concatenate(
                (training_features, candidate_features[inspected_rows])
            )
            remaining_features = candidate_features[available]

            trees = ExtraTreesRegressor(
                n_estimators=64,
                min_samples_leaf=2,
                random_state=random.getrandbits(32),
            )
            trees.fit(known_features, utility)
            tree_predictions = np.asarray(
                [tree.predict(remaining_features) for tree in trees.estimators_]
            )
            predicted_utility = tree_predictions.mean(axis=0)

            if len(known_goals) >= 12:
                boosting = GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.05,
                    max_depth=2,
                    min_samples_leaf=3,
                    random_state=random.getrandbits(32),
                )
                boosting.fit(known_features, utility)
                predicted_utility = (
                    0.6 * boosting.predict(remaining_features)
                    + 0.4 * predicted_utility
                )

            # Favor strong predictions, with some room to probe uncertain cars.
            priority = predicted_utility + 0.35 * tree_predictions.std(axis=0)
            index = available.pop(int(np.argmax(priority)))

        car_id = candidate_ids[index]
        observed_goals.append(goals_from(oracle(car_id)))
        inspected_ids.append(car_id)
        inspected_rows.append(index)

    measured = np.asarray(observed_goals, dtype=float)
    reference = training_goals if len(train) else measured
    scores = goal_scores(measured, reference)
    selected = max(
        range(len(inspected_ids)),
        key=lambda i: (direction * scores[i], direction * inspected_ids[i]),
    )
    return {"selected_id": inspected_ids[selected], "inspected_ids": inspected_ids}
