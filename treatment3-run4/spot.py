from random import randrange

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold


def spot(train, test):
    """Score unusual measurements and fuel-economy claims in test order."""
    if not test:
        return {"scores": [], "flags": []}

    columns = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    origins = (1, 2, 3)

    def measurements(cars):
        return np.asarray([[car[column] for column in columns] for car in cars],
                          dtype=float)

    observed = measurements(test)
    finite = np.isfinite(observed)
    invalid = np.any(~finite | (observed <= 0), axis=1)
    for index in (0, 2):
        values = observed[finite[:, index], index]
        invalid[finite[:, index]] |= values != np.floor(values)
    invalid |= np.asarray([car["origin"] not in origins for car in test])
    scores = np.where(invalid, 2.0, 0.0)

    if train:
        reference = measurements(train)
        low = reference.min(axis=0)
        high = reference.max(axis=0)
        medians = np.median(reference, axis=0)
        # Allow modest extrapolation beyond the observed training range.
        tolerance = np.maximum(
            0.1 * (high - low),
            [0.5, 10.0, 0.5, 100.0, 1.0, 2.0],
        )
        clean = np.where(finite, observed, medians)
        excess = np.maximum(0.0, np.maximum(low - clean, clean - high))
        scores = np.maximum(scores, np.max(excess / tolerance, axis=1))

        if len(train) >= 20:
            def encode(cars, values):
                origin_bits = [
                    [car["origin"] == origin for origin in origins]
                    for car in cars
                ]
                return np.column_stack((values, origin_bits))

            training_data = encode(train, reference)
            # Keep extreme inputs from distorting predictions for other fields.
            test_data = encode(test, np.clip(clean, low, high))
            folds = list(KFold(
                n_splits=5, shuffle=True, random_state=randrange(2**32)
            ).split(training_data))

            def residuals(target, predictors):
                x = training_data[:, predictors]
                y = reference[:, target]
                x_test = test_data[:, predictors]
                model = GradientBoostingRegressor(
                    n_estimators=120,
                    learning_rate=0.05,
                    max_depth=2,
                    min_samples_leaf=5,
                    random_state=randrange(2**32),
                )
                held_out = np.empty(len(train))
                for fit, validation in folds:
                    model.fit(x[fit], y[fit])
                    held_out[validation] = model.predict(x[validation])
                predicted = model.fit(x, y).predict(x_test)
                return y - held_out, clean[:, target] - predicted

            # Check whether each measurement is plausible given the others.
            # MPG is excluded from these predictors so a bad claim cannot
            # make otherwise consistent measurements look unusual.
            for target, minimum in ((0, 1.25), (1, 25.0), (3, 300.0), (4, 2.5)):
                predictors = [index for index in range(9)
                              if index not in (target, 5)]
                baseline, errors = residuals(target, predictors)
                limit = max(minimum, np.quantile(np.abs(baseline), 0.985))
                scores = np.maximum(scores, np.abs(errors) / limit)

            baseline, errors = residuals(5, [0, 1, 2, 3, 4, 6, 7, 8])
            upper = max(4.0, np.quantile(baseline, 0.975))
            lower = max(4.0, -np.quantile(baseline, 0.015))
            scores = np.maximum(scores, np.maximum(errors / upper, -errors / lower))

    return {
        "scores": [float(score) for score in scores],
        "flags": [bool(score > 1.0) for score in scores],
    }
