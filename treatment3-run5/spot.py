from math import isfinite

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def spot(train, test):
    """Score unusual measurements and suspicious MPG claims in test order."""
    if not test:
        return {"scores": [], "flags": []}

    names = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+", "origin")

    def measurements(cars):
        values = np.asarray(
            [[car[name] for name in names] for car in cars], dtype=float
        )
        values[~np.isfinite(values)] = np.nan
        return values

    observed = measurements(test)
    scores = np.zeros(len(test))
    invalid = np.isnan(observed).any(axis=1) | (observed <= 0).any(axis=1)
    invalid |= ~np.isin(observed[:, 6], (1, 2, 3))
    invalid |= (observed[:, 0] % 1 != 0) | (observed[:, 2] % 1 != 0)
    scores[invalid] = 5.0

    if train:
        reference = measurements(train)
        low = reference[:, :6].min(axis=0)
        high = reference[:, :6].max(axis=0)
        padding = np.maximum(0.08 * (high - low), [1, 8, 1, 100, 1, 2])
        outside = np.maximum(
            0, np.maximum(low - observed[:, :6], observed[:, :6] - high)
        )
        scores = np.maximum(
            scores, np.max(np.nan_to_num(outside) / padding, axis=1)
        )

        # Check engine size against the observed range for its cylinder count.
        for cylinders in np.unique(reference[:, 0]):
            volumes = reference[reference[:, 0] == cylinders, 1]
            if len(volumes) < 3:
                continue
            matching = (observed[:, 0] == cylinders) & np.isfinite(observed[:, 1])
            actual = observed[matching, 1]
            gap = np.maximum(volumes.min() - actual, actual - volumes.max())
            allowance = max(12.0, 0.15 * np.ptp(volumes))
            scores[matching] = np.maximum(scores[matching], gap / allowance)

        if len(train) >= 12:
            # Encode origin as a category and impute missing predictors only.
            filled = np.where(np.isnan(observed), np.median(reference, axis=0), observed)

            def encode(values):
                origin = values[:, 6, None] == np.array([1, 2, 3])
                return np.column_stack((values[:, :6], origin))

            training = encode(reference)
            incoming = encode(filled)
            folds = np.arange(len(train)) % 5

            # Calibrate predictive errors on cars held out from each fit.
            # The MPG model checks the claim against the other measurements.
            checks = (
                (1, (0, 2, 3, 4, 6, 7, 8), 22.0),
                (3, (0, 1, 2, 4, 6, 7, 8), 425.0),
                (4, (0, 1, 2, 3, 6, 7, 8), 3.5),
                (5, (0, 1, 2, 3, 4, 6, 7, 8), 4.0),
            )
            for target, predictors, minimum in checks:
                features = training[:, predictors]
                values = training[:, target]
                model = GradientBoostingRegressor(
                    n_estimators=150,
                    learning_rate=0.05,
                    max_depth=3,
                    min_samples_leaf=min(5, max(2, len(train) // 10)),
                    random_state=0,
                )
                predicted = np.empty(len(train))
                for fold in range(5):
                    held_out = folds == fold
                    model.fit(features[~held_out], values[~held_out])
                    predicted[held_out] = model.predict(features[held_out])

                errors = values - predicted
                model.fit(features, values)
                residual = observed[:, target] - model.predict(incoming[:, predictors])
                if target == 5:
                    # High claims get their own threshold, while low values
                    # can still be flagged as measurement errors.
                    upper = max(minimum, float(np.quantile(errors, 0.975)))
                    lower = max(minimum, float(-np.quantile(errors, 0.015)))
                    evidence = np.maximum(residual / upper, -residual / lower)
                else:
                    limit = max(minimum, float(np.quantile(np.abs(errors), 0.985)))
                    evidence = np.abs(residual) / limit
                scores = np.maximum(scores, np.nan_to_num(evidence))

    return {
        "scores": scores.tolist(),
        "flags": (scores > 1.0).tolist(),
    }
