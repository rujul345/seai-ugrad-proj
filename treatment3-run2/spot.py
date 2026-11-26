import random

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold


def spot(train, test):
    """Score unusual measurements and fuel-economy claims in input order."""
    if not test:
        return {"scores": [], "flags": []}

    names = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
    discrete = {0: (3, 4, 5, 6, 8), 2: tuple(range(70, 83)), 3: (1, 2, 3)}

    def measurements(cars):
        return np.asarray(
            [[car.get(name) for name in names] for car in cars], dtype=float
        ).reshape(-1, len(names))

    observed = measurements(test)
    reference = measurements(train)
    finite = np.isfinite(observed)
    scores = np.zeros(len(test), dtype=float)

    invalid = ~finite | (observed <= 0)
    for column, allowed in discrete.items():
        invalid[:, column] |= ~np.isin(observed[:, column], allowed)
    scores[invalid.any(axis=1)] = 3.0

    if len(reference):
        # Allow modest extrapolation beyond the observed range.
        low = reference.min(axis=0)
        high = reference.max(axis=0)
        spread = np.subtract(*np.percentile(reference, [75, 25], axis=0))
        margin = np.maximum.reduce(
            [0.12 * spread, 0.04 * (high - low), 0.02 * np.abs(high)]
        )
        overflow = np.maximum(low - observed, observed - high)
        range_scores = np.where(
            finite, overflow / np.maximum(margin, 0.1), 0.0
        )
        scores = np.maximum(scores, range_scores.max(axis=1))

    if len(reference) >= 12:
        # Invalid entries already carry a flag. Replace them for prediction
        # so the regressors always receive finite, in-range inputs.
        predictors = np.where(invalid, np.median(reference, axis=0), observed)
        predictors = np.clip(predictors, low, high)

        origin_values = discrete[3]

        def encode(rows, columns):
            return np.column_stack(
                [rows[:, column] for column in columns]
                + [rows[:, 3] == origin for origin in origin_values]
            )

        folds = list(
            KFold(
                n_splits=5, shuffle=True, random_state=random.randrange(2**32)
            ).split(reference)
        )

        # Predict each measurement without using its own value. Out-of-fold
        # errors give each measurement a threshold in its original units.
        models = (
            (1, (0, 2, 4), 12.0),
            (4, (0, 1, 2), 120.0),
            (5, (0, 1, 2, 4), 1.0),
            (6, (0, 1, 2, 4, 5), 4.0),
        )
        for target, columns, minimum_error in models:
            known_inputs = encode(reference, columns)
            test_inputs = encode(predictors, columns)
            known_values = reference[:, target]
            out_of_fold = np.empty(len(reference))
            model = ExtraTreesRegressor(
                n_estimators=96,
                min_samples_leaf=3,
                random_state=random.randrange(2**32),
            )
            for fit, held_out in folds:
                model.fit(known_inputs[fit], known_values[fit])
                out_of_fold[held_out] = model.predict(known_inputs[held_out])

            model.fit(known_inputs, known_values)
            predicted = model.predict(test_inputs)
            residuals = known_values - out_of_fold
            residual = np.where(
                finite[:, target], observed[:, target] - predicted, 0.0
            )

            if target == 6:
                # Overstated economy and unusually low readings can have
                # different error distributions, especially with rounded MPG.
                upper = max(minimum_error, np.quantile(residuals, 0.975))
                lower = max(minimum_error, np.quantile(-residuals, 0.99))
                conditional_scores = np.maximum(residual / upper, -residual / lower)
            else:
                limit = max(minimum_error, np.quantile(np.abs(residuals), 0.98))
                conditional_scores = np.abs(residual) / limit

            scores = np.maximum(scores, conditional_scores)

    return {"scores": scores.tolist(), "flags": (scores > 1.0).tolist()}
