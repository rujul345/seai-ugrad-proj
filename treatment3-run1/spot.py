import random
from math import isfinite

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold


def spot(train, test):
    """Score unusual measurements and MPG claims in test order."""
    if not test:
        return {"scores": [], "flags": []}

    measurements = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    minimum_errors = (1.5, 25.0, 3.0, 350.0, 3.0, 5.0)

    def valid_measurement(name, value):
        if value is None or not isfinite(value) or value <= 0:
            return False
        if name == "Model":
            return 70 <= value <= 82 and value == int(value)
        if name == "Clndrs":
            return value == int(value)
        return True

    def measurement_row(car):
        return [
            car[name] if valid_measurement(name, car[name]) else np.nan
            for name in measurements
        ]

    def encode_origins(cars):
        return np.asarray(
            [[car["origin"] == origin for origin in (1, 2, 3)] for car in cars],
            dtype=float,
        )

    observed = np.asarray([measurement_row(car) for car in test], dtype=float)
    test_origins = encode_origins(test)
    invalid = np.isnan(observed).any(axis=1) | ~test_origins.any(axis=1)
    scores = np.where(invalid, 2.0, 0.0)

    if train:
        reference = np.asarray(
            [[car[name] for name in measurements] for car in train], dtype=float
        )
        low = reference.min(axis=0)
        high = reference.max(axis=0)
        typical = np.median(reference, axis=0)
        margins = np.maximum(0.08 * (high - low), np.asarray(minimum_errors) / 2)
        beyond_range = np.maximum(
            np.maximum(low - observed, observed - high), 0.0
        )
        range_scores = np.nan_to_num(beyond_range / margins, nan=0.0)
        scores = np.maximum(scores, range_scores.max(axis=1))

        if len(train) >= 5:
            train_origins = encode_origins(train)
            # Use typical values for invalid inputs and keep extrapolation in the
            # range score. The models compare cars within the measured range.
            comparable = np.clip(
                np.where(np.isnan(observed), typical, observed), low, high
            )
            folds = list(
                KFold(
                    n_splits=5,
                    shuffle=True,
                    random_state=random.randrange(2**32),
                ).split(reference)
            )

            for target, minimum_error in enumerate(minimum_errors):
                # Check physical measurements without relying on the MPG claim.
                # For MPG itself, use all the physical measurements.
                predictors = [index for index in range(5) if index != target]
                train_features = np.column_stack(
                    (reference[:, predictors], train_origins)
                )
                test_features = np.column_stack(
                    (comparable[:, predictors], test_origins)
                )
                actual = reference[:, target]
                held_out_errors = np.empty(len(train))
                model = ExtraTreesRegressor(
                    n_estimators=96,
                    min_samples_leaf=2,
                    random_state=random.randrange(2**32),
                )

                for fit, validation in folds:
                    model.fit(train_features[fit], actual[fit])
                    held_out_errors[validation] = (
                        actual[validation] - model.predict(train_features[validation])
                    )

                # Calibrate both tails on cars excluded from their own fits.
                lower, upper = np.quantile(held_out_errors, [0.015, 0.985])
                model.fit(train_features, actual)
                error = observed[:, target] - model.predict(test_features)
                conditional_scores = np.maximum(
                    error / max(upper, minimum_error),
                    -error / max(-lower, minimum_error),
                )
                scores = np.fmax(scores, conditional_scores)

    return {
        "scores": scores.tolist(),
        "flags": (scores > 1.0).tolist(),
    }
