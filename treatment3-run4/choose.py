from random import randrange

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def choose(train, candidates, budget, objective, oracle):
    """Use test drives to find a candidate with an extreme overall goal score."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("choose requires a candidate and at least one test drive")

    goal_columns = ("Lbs-", "Acc+", "Mpg+")
    numeric_columns = ("Clndrs", "Volume", "Model")
    candidates_by_id = {car["car_id"]: car for car in candidates}
    pool = list(candidates_by_id.values())
    drive_count = min(budget, len(pool))
    direction = 1 if objective == "best" else -1

    defaults = {}
    for column in numeric_columns:
        values = [car[column] for car in train if car[column] is not None]
        defaults[column] = sum(values) / len(values) if values else 0.0

    def encode(car):
        numeric = [
            car[column] if car[column] is not None else defaults[column]
            for column in numeric_columns
        ]
        return numeric + [int(car["origin"] == origin) for origin in (1, 2, 3)]

    def goal_values(car):
        return [car[column] for column in goal_columns]

    def goal_bounds(values):
        low = values.min(axis=0)
        high = values.max(axis=0)
        spans = high - low
        return np.array([low[0], high[1], high[2]]), spans

    def scores(values, ideal, spans):
        # Match remember's squared distance to the training-set ideal.
        offsets = np.divide(
            values - ideal,
            spans,
            out=np.zeros_like(values, dtype=float),
            where=spans > 0,
        )
        return np.sum(offsets ** 2, axis=-1)

    features = np.asarray([encode(car) for car in pool], dtype=float)
    if train:
        training_features = np.asarray([encode(car) for car in train], dtype=float)
        training_goals = np.asarray([goal_values(car) for car in train], dtype=float)
        ideal, spans = goal_bounds(training_goals)
        training_scores = scores(training_goals, ideal, spans)

        def predict(target):
            model = GradientBoostingRegressor(
                n_estimators=140,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=4,
                random_state=randrange(2**32),
            )
            return model.fit(training_features, target).predict(features)

        # The direct model learns the overall score, including variation
        # that would be lost by scoring only the predicted mean goals.
        predicted_goals = np.column_stack([
            predict(training_goals[:, index]) for index in range(len(goal_columns))
        ])
        baseline = 0.7 * predict(training_scores) + 0.3 * scores(
            predicted_goals, ideal, spans
        )

        if drive_count < len(pool):
            # Share measured prediction errors among cars with similar inputs.
            scaled = features / np.array([2.0, 55.0, 3.0, 1.0, 1.0, 1.0])
            differences = scaled[:, None, :] - scaled[None, :, :]
            similarity = np.exp(-0.5 * np.sum(differences ** 2, axis=-1))
    else:
        # With no labeled examples, use engine size, cylinders, and model year
        # to prioritize drives, then rank the cars on their measured goals.
        baseline = features[:, 0] / 2 + features[:, 1] / 55 - features[:, 2] / 3

    inspected_indices = []
    inspected_ids = []
    measured_goals = []
    residuals = []
    remaining = set(range(len(pool)))
    estimates = baseline

    for _ in range(drive_count):
        if drive_count == len(pool):
            index = len(inspected_indices)
        else:
            index = min(
                remaining,
                key=lambda i: (direction * estimates[i], direction * pool[i]["car_id"]),
            )

        car_id = pool[index]["car_id"]
        measured = goal_values(oracle(car_id))
        inspected_indices.append(index)
        inspected_ids.append(car_id)
        measured_goals.append(measured)
        remaining.remove(index)

        if train and len(inspected_ids) < drive_count < len(pool):
            residuals.append(float(scores(np.asarray(measured), ideal, spans) - baseline[index]))
            observed_similarity = similarity[np.ix_(inspected_indices, inspected_indices)]
            weights = np.linalg.solve(
                observed_similarity + 0.75 * np.eye(len(inspected_indices)),
                residuals,
            )
            estimates = baseline + similarity[:, inspected_indices] @ weights

    measured_goals = np.asarray(measured_goals, dtype=float)
    if not train:
        ideal, spans = goal_bounds(measured_goals)

    measured_scores = scores(measured_goals, ideal, spans)
    selected = min(
        range(len(inspected_ids)),
        key=lambda i: (direction * measured_scores[i], direction * inspected_ids[i]),
    )
    return {"selected_id": inspected_ids[selected], "inspected_ids": inspected_ids}
