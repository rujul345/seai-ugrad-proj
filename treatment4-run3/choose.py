import random

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor

from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """Find a best or worst candidate using at most budget test drives."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("selection requires a candidate and a positive budget")

    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1
    rank_key = "best_ids" if objective == "best" else "worst_ids"
    inspected = []
    measured = []
    remaining = list(candidates)

    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            car["origin"] == 1,
            car["origin"] == 2,
            car["origin"] == 3,
        ]

    def inspect(car):
        car_id = car["car_id"]
        results = oracle(car_id)
        inspected.append(car_id)
        measured.append({**car, **{goal: results[goal] for goal in goals}})

    limit = min(budget, len(remaining))
    while len(inspected) < limit:
        if len(remaining) == limit - len(inspected):
            for car in remaining:
                inspect(car)
            break

        labeled = list(train) + measured
        if len(labeled) < 2:
            index = min(range(len(remaining)), key=lambda i: remaining[i]["car_id"])
            inspect(remaining.pop(index))
            continue

        scales = []
        for goal in goals:
            low = min(car[goal] for car in labeled)
            high = max(car[goal] for car in labeled)
            if high > low:
                ideal = low if goal.endswith("-") else high
                scales.append((goal, ideal, high - low))

        # Learn the same squared distance to the ideal that remember uses.
        targets = [
            sum(((car[goal] - ideal) / span) ** 2 for goal, ideal, span in scales)
            for car in labeled
        ]
        if min(targets) == max(targets):
            index = min(range(len(remaining)), key=lambda i: remaining[i]["car_id"])
        else:
            known_features = [features(car) for car in labeled]
            unknown_features = [features(car) for car in remaining]

            trees = ExtraTreesRegressor(
                n_estimators=96,
                min_samples_leaf=2,
                random_state=random.getrandbits(32),
            )
            boosting = GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=2,
                min_samples_leaf=4,
                random_state=random.getrandbits(32),
            )
            trees.fit(known_features, targets)
            boosting.fit(known_features, targets)

            tree_predictions = np.array(
                [tree.predict(unknown_features) for tree in trees.estimators_]
            )
            predicted = (
                tree_predictions.mean(axis=0) + boosting.predict(unknown_features)
            ) / 2
            # After the first drive, give uncertain contenders a modest bonus.
            priority = direction * predicted
            if inspected:
                priority -= 0.25 * tree_predictions.std(axis=0)
            index = min(
                range(len(remaining)),
                key=lambda i: (priority[i], remaining[i]["car_id"]),
            )

        inspect(remaining.pop(index))

    labeled = list(train) + measured
    ranked = remember(labeled, k=len(labeled))[rank_key]
    inspected_set = set(inspected)
    selected_id = next(car_id for car_id in ranked if car_id in inspected_set)
    return {"selected_id": selected_id, "inspected_ids": inspected}
