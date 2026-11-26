import random

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def choose(train, candidates, budget, objective, oracle):
    """Test promising candidates and return the best measured result for the objective."""
    candidates = list(candidates)
    limit = min(budget, len(candidates))
    if limit < 1:
        raise ValueError("At least one candidate and one test drive are required.")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'.")

    goals = ("Lbs-", "Acc+", "Mpg+")
    if train:
        bounds = [
            (min(car[goal] for car in train), max(car[goal] for car in train))
            for goal in goals
        ]
    else:
        # Use approximate auto93 ranges when there are no reference cars.
        bounds = [(1600, 5200), (8, 25), (10, 50)]

    direction = -1 if objective == "best" else 1

    def utility(car):
        # Use the same squared distance from the ideal as remember.py.
        distance = 0.0
        for goal, (low, high) in zip(goals, bounds):
            if high == low:
                continue
            shortfall = car[goal] - low if goal.endswith("-") else high - car[goal]
            distance += (shortfall / (high - low)) ** 2
        return direction * distance

    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            car["origin"] == 1,
            car["origin"] == 2,
            car["origin"] == 3,
        ]

    if len(candidates) == 1:
        car_id = int(candidates[0]["car_id"])
        oracle(car_id)
        return {"selected_id": car_id, "inspected_ids": [car_id]}

    candidate_features = [features(car) for car in candidates]
    known_features = [features(car) for car in train]
    known_utilities = [utility(car) for car in train]

    # Engine size and model year give a starting order for a cold start.
    priority = [
        direction * (row[1] / 100 - (row[2] - 70) / 12)
        for row in candidate_features
    ]
    available = list(range(len(candidates)))
    inspected_ids = []
    selected_id = None
    selected_utility = float("-inf")

    for step in range(limit):
        # Refresh the surrogate after the first drive and as feedback accrues.
        if (
            (step <= 1 or step % 4 == 0)
            and len(available) > 1
            and len(known_utilities) >= 3
            and min(known_utilities) < max(known_utilities)
        ):
            trees = ExtraTreesRegressor(
                n_estimators=128,
                min_samples_leaf=2,
                random_state=random.randrange(2**32),
            )
            trees.fit(known_features, known_utilities)
            remaining_features = np.asarray(
                [candidate_features[index] for index in available], dtype=float
            )
            predictions = np.asarray(
                [tree.predict(remaining_features) for tree in trees.estimators_]
            )
            mean = predictions.mean(axis=0)
            spread = predictions.std(axis=0)

            if len(known_utilities) >= 12:
                boosting = GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.05,
                    max_depth=2,
                    min_samples_leaf=3,
                    random_state=random.randrange(2**32),
                )
                boosting.fit(known_features, known_utilities)
                mean = 0.65 * mean + 0.35 * boosting.predict(remaining_features)

            # After the first drive, allow uncertain candidates to move up.
            optimism = 0.15 if step == 0 else 0.5
            for index, score in zip(available, mean + optimism * spread):
                priority[index] = score

        index = max(
            available,
            key=lambda i: (priority[i], direction * candidates[i]["car_id"]),
        )
        available.remove(index)
        car_id = int(candidates[index]["car_id"])
        measured_utility = utility(oracle(car_id))
        inspected_ids.append(car_id)
        known_features.append(candidate_features[index])
        known_utilities.append(measured_utility)

        if (
            selected_id is None
            or (measured_utility, direction * car_id)
            > (selected_utility, direction * selected_id)
        ):
            selected_id = car_id
            selected_utility = measured_utility

    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
