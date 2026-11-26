import random
from math import dist

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from guess import guess
from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """train: cars, all columns known. candidates: cars, features only.
    objective: "best" or "worst", judged overall on the three goals.
    oracle(car_id) test-drives one candidate and returns its goal values as a
    dict, e.g. {"Lbs-": 2130, "Acc+": 16.5, "Mpg+": 30}. Each call uses one
    of budget test drives; calls beyond budget fail. Return
    {"selected_id": int, "inspected_ids": [...]}: the candidate you judge
    best (or worst), which must be one of the cars you test-drove, and
    every car_id you passed to oracle, in order, with no repeats.
    """
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    remaining = {int(car["car_id"]): car for car in candidates}
    drives = min(budget, len(remaining))
    if drives < 1:
        raise ValueError("choose requires a candidate and at least one test drive")

    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = -1 if objective == "best" else 1
    known = list(train)
    inspected_ids = []
    inspected_set = set()

    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            car["origin"] == 1,
            car["origin"] == 2,
            car["origin"] == 3,
        ]

    for _ in range(drives):
        if len(remaining) == 1 or drives == len(inspected_ids) + len(remaining):
            car_id = next(iter(remaining))
        elif not known:
            car_id = random.choice(list(remaining))
        else:
            scales = []
            for goal in goals:
                low = min(car[goal] for car in known)
                high = max(car[goal] for car in known)
                if high > low:
                    ideal = low if goal.endswith("-") else high
                    scales.append((goal, ideal, high - low))

            zero = [0.0] * len(scales)
            distances = [
                dist(
                    [(car[goal] - ideal) / span for goal, ideal, span in scales],
                    zero,
                )
                for car in known
            ]
            pending = list(remaining.values())
            if not scales:
                car_id = random.choice(list(remaining))
            else:
                # Reuse the feature-based boosting model with distance as its target.
                score_train = [
                    {**car, "Mpg+": distance}
                    for car, distance in zip(known, distances)
                ]
                boosted = np.asarray(guess(score_train, pending)["mpg"])

                forest = ExtraTreesRegressor(
                    n_estimators=64,
                    min_samples_leaf=2,
                    random_state=random.randrange(2**32),
                )
                forest.fit([features(car) for car in known], distances)
                pending_features = [features(car) for car in pending]
                tree_scores = np.asarray([
                    tree.predict(pending_features) for tree in forest.estimators_
                ])

                # Favor promising cars while giving uncertain estimates a chance.
                predicted = 0.5 * (boosted + tree_scores.mean(axis=0))
                priority = direction * predicted + 0.5 * tree_scores.std(axis=0)
                car_id = int(pending[int(priority.argmax())]["car_id"])

        measured = {**remaining.pop(car_id), **oracle(car_id), "car_id": car_id}
        known.append(measured)
        inspected_ids.append(car_id)
        inspected_set.add(car_id)

    # Rank measured outcomes on a common scale and select an inspected car.
    ranked_ids = remember(known, k=len(known))[objective + "_ids"]
    selected_id = next(car_id for car_id in ranked_ids if car_id in inspected_set)
    return {"selected_id": int(selected_id), "inspected_ids": inspected_ids}
