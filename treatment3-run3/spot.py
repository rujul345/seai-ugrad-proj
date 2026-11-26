import random

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def spot(train, test):
    """Score unusual measurements and MPG claims in the original test order."""
    if not test:
        return {"scores": [], "flags": []}

    numeric = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    valid_origins = (1, 2, 3)

    def measurements(car):
        return [car[column] for column in numeric]

    def origins(cars):
        return np.asarray([[car["origin"] == value for value in valid_origins]
                           for car in cars], dtype=float)

    observed = np.asarray([measurements(car) for car in test], dtype=float)
    test_origins = origins(test)
    invalid = ~np.isfinite(observed).all(axis=1) | (test_origins.sum(axis=1) != 1)
    invalid |= (
        (observed[:, 0] <= 0)
        | (observed[:, 0] != np.floor(observed[:, 0]))
        | (observed[:, 2] != np.floor(observed[:, 2]))
        | (observed[:, [1, 3, 4, 5]] <= 0).any(axis=1)
    )
    scores = np.where(invalid, 2.0, 0.0)

    if train:
        reference = np.asarray([measurements(car) for car in train], dtype=float)
        reference_origins = origins(train)
        low = reference.min(axis=0)
        high = reference.max(axis=0)
        span = high - low
        scale = np.where(span > 0, span, np.maximum(1.0, np.abs(low)))

        # Score excursions beyond the training range, with room for clean
        # cars to extend the range slightly.
        safe = np.where(np.isfinite(observed), observed, low)
        bounded = np.clip(safe, low, high)
        excursions = np.abs(safe - bounded) / scale
        tolerance = np.where(span > 0, 0.12, 0.05)
        scores = np.maximum(scores, (excursions / tolerance).max(axis=1))

        if len(train) >= 2:
            # Compare complete measurement profiles, treating origin as a
            # category and holding each reference car out of its own search.
            def nearest(left, left_origins, leave_self_out=False):
                distances = np.linalg.norm(
                    left[:, None, :] - scaled_reference[None, :, :], axis=2
                )
                same_origin = left_origins @ reference_origins.T
                distances = np.hypot(distances, 0.15 * (1 - same_origin))
                if leave_self_out:
                    np.fill_diagonal(distances, np.inf)
                return distances.min(axis=1)

            scaled_reference = (reference - low) / scale
            reference_distances = nearest(
                scaled_reference, reference_origins, leave_self_out=True
            )
            distance_limit = max(0.15, float(np.quantile(reference_distances, 0.98)))
            test_distances = nearest((bounded - low) / scale, test_origins)
            scores = np.maximum(scores, test_distances / distance_limit)

        if len(train) >= 12:
            # Calibrate MPG errors on cars excluded from model fitting.
            predictors = np.column_stack((scaled_reference[:, :-1], reference_origins))
            test_predictors = np.column_stack(
                (((bounded - low) / scale)[:, :-1], test_origins)
            )
            mpg = reference[:, -1]
            order = list(range(len(train)))
            random.shuffle(order)
            folds = np.array_split(order, 5)
            errors = np.empty(len(train), dtype=float)
            test_predictions = []
            for fold_index, validation in enumerate(folds):
                fitting = np.concatenate(folds[:fold_index] + folds[fold_index + 1:])
                model = GradientBoostingRegressor(
                    loss="huber",
                    n_estimators=120,
                    learning_rate=0.05,
                    max_depth=3,
                    min_samples_leaf=min(5, max(2, len(fitting) // 20)),
                    random_state=random.getrandbits(32),
                )
                model.fit(predictors[fitting], mpg[fitting])
                errors[validation] = mpg[validation] - model.predict(predictors[validation])
                test_predictions.append(model.predict(test_predictors))

            residual = safe[:, -1] - np.median(test_predictions, axis=0)
            upper_limit = max(5.0, float(np.quantile(errors, 0.98)))
            lower_limit = max(5.0, float(np.quantile(-errors, 0.98)))
            mpg_scores = np.maximum(residual / upper_limit, -residual / lower_limit)
            scores = np.maximum(scores, mpg_scores)

    return {
        "scores": scores.tolist(),
        "flags": (scores > 1.0).tolist(),
    }
