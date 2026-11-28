from random import randrange, shuffle

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def spot(train, test):
    """Score each test car for unusual measurements or suspicious MPG."""
    if not test:
        return {"scores": [], "flags": []}
    if not train:
        return {"scores": [0.0] * len(test), "flags": [False] * len(test)}

    continuous = ("Volume", "Lbs-", "Acc+", "Mpg+")
    discrete = ("Clndrs", "Model", "origin")
    reference = np.asarray(
        [[car[name] for name in continuous] for car in train], dtype=float
    )
    incoming = np.asarray(
        [[car[name] for name in continuous] for car in test], dtype=float
    )

    lower = reference.min(axis=0)
    upper = reference.max(axis=0)
    q10, q90 = np.percentile(reference, [10, 90], axis=0)
    minimum_scales = np.array([5.0, 75.0, 0.5, 2.0])
    range_margin = np.maximum(0.12 * (q90 - q10), minimum_scales)

    valid = np.isfinite(incoming)
    filled = np.where(valid, incoming, np.median(reference, axis=0))
    outside = np.maximum(lower - filled, filled - upper) / range_margin
    scores = np.maximum(0.0, outside.max(axis=1))
    scores = np.maximum(scores, 3.0 * (~valid).any(axis=1))

    cylinders = {car["Clndrs"] for car in train} | {3, 4, 5, 6, 8}
    allowed = (cylinders, set(range(70, 83)), {1, 2, 3})
    for index, car in enumerate(test):
        if any(car[name] not in values for name, values in zip(discrete, allowed)):
            scores[index] = max(scores[index], 3.0)

    if len(train) >= 20:
        def encode(cars):
            return np.asarray([
                [
                    car["Clndrs"] if car["Clndrs"] in cylinders else 4,
                    car["Model"] if car["Model"] in allowed[1] else 76,
                    car["origin"] == 1,
                    car["origin"] == 2,
                    car["origin"] == 3,
                ]
                for car in cars
            ], dtype=float)

        train_profile = encode(train)
        test_profile = encode(test)
        # The range scores retain the magnitude of extreme values.
        bounded = np.clip(filled, lower, upper)
        order = list(range(len(train)))
        shuffle(order)
        folds = [np.asarray(order[offset::5]) for offset in range(5)]

        def predict(features, values, queries):
            model = GradientBoostingRegressor(
                n_estimators=140,
                learning_rate=0.05,
                max_depth=2,
                min_samples_leaf=5,
                random_state=randrange(2**32),
            )
            return model.fit(features, values).predict(queries)

        for target in range(len(continuous)):
            # Assess each measurement against the other non-MPG measurements.
            # The MPG claim never serves as evidence for a measurement.
            predictors = [index for index in range(3) if index != target]
            train_features = np.column_stack((train_profile, reference[:, predictors]))
            test_features = np.column_stack((test_profile, bounded[:, predictors]))
            values = reference[:, target]
            residuals = np.empty(len(train))

            # Held-out errors include ordinary prediction error and data variation.
            for held_out in folds:
                fitting = np.ones(len(train), dtype=bool)
                fitting[held_out] = False
                residuals[held_out] = values[held_out] - predict(
                    train_features[fitting], values[fitting], train_features[held_out]
                )

            low_error, high_error = np.percentile(residuals, [1.5, 98.5])
            low_limit = max(-low_error, minimum_scales[target])
            high_limit = max(high_error, minimum_scales[target])
            errors = filled[:, target] - predict(train_features, values, test_features)
            conditional = np.maximum(-errors / low_limit, errors / high_limit)
            scores = np.maximum(scores, conditional)

    result = [float(score) for score in scores]
    return {"scores": result, "flags": [score > 1.0 for score in result]}
