import random
from statistics import median

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def choose(train, candidates, budget, objective, oracle):
    """Use predicted goals to prioritize test drives and measured goals to select."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    candidates = sorted(candidates, key=lambda car: car["car_id"])
    limit = min(budget, len(candidates))
    if limit <= 0:
        raise ValueError("choose requires a candidate and at least one test drive")

    goal_ranges = []
    for column, maximize in (("Lbs-", False), ("Acc+", True), ("Mpg+", True)):
        values = [car[column] for car in train]
        if values:
            low, high = min(values), max(values)
            if high > low:
                goal_ranges.append((column, high if maximize else low, high - low))

    def score(car):
        return sum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in goal_ranges
        )

    direction = 1 if objective == "best" else -1

    if limit < len(candidates) and goal_ranges:
        numeric_columns = ("Clndrs", "Volume", "Model")
        fill_values = {}
        for column in numeric_columns:
            values = [car[column] for car in train if car[column] is not None]
            fill_values[column] = median(values) if values else 0

        def features(car):
            row = []
            for column in numeric_columns:
                value = car[column]
                row.append(fill_values[column] if value is None else value)
            row.extend(int(car["origin"] == origin) for origin in (1, 2, 3))
            return row

        train_features = [features(car) for car in train]
        candidate_features = [features(car) for car in candidates]
        train_goals = [
            [(car[column] - ideal) / span for column, ideal, span in goal_ranges]
            for car in train
        ]

        trees = ExtraTreesRegressor(
            n_estimators=256,
            min_samples_leaf=3,
            random_state=random.randrange(2**32),
        )
        tree_targets = train_goals if len(goal_ranges) > 1 else [
            row[0] for row in train_goals
        ]
        trees.fit(train_features, tree_targets)

        boosted_predictions = []
        for targets in zip(*train_goals):
            boosted = GradientBoostingRegressor(
                n_estimators=160,
                learning_rate=0.04,
                max_depth=2,
                min_samples_leaf=4,
                random_state=random.randrange(2**32),
            )
            boosted.fit(train_features, targets)
            boosted_predictions.append(boosted.predict(candidate_features))

        boosted_predictions = np.column_stack(boosted_predictions)
        tree_predictions = np.stack([
            tree.predict(candidate_features).reshape(len(candidates), len(goal_ranges))
            for tree in trees.estimators_
        ])

        # Favor promising cars while giving uncertain predictions a chance.
        ensemble_predictions = (tree_predictions + boosted_predictions) / 2
        predicted_scores = np.sum(ensemble_predictions ** 2, axis=2)
        priority = direction * predicted_scores.mean(axis=0) - (
            0.25 * predicted_scores.std(axis=0)
        )
        order = sorted(
            range(len(candidates)),
            key=lambda index: (priority[index], candidates[index]["car_id"]),
        )
    else:
        order = range(len(candidates))

    inspected_ids = []
    selected_id = None
    selected_key = None
    for index in order[:limit]:
        car_id = int(candidates[index]["car_id"])
        measured_goals = oracle(car_id)
        inspected_ids.append(car_id)
        tie_break = car_id if objective == "best" else -car_id
        key = (direction * score(measured_goals), tie_break)
        if selected_key is None or key < selected_key:
            selected_id = car_id
            selected_key = key

    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
