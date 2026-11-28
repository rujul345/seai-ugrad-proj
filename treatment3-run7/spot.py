import random

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


def spot(train, test):
    """Score measurement anomalies and fuel-economy claims in test order."""
    if not test:
        return {"scores": [], "flags": []}

    columns = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    origins = (1, 2, 3)

    def measurements(cars):
        return np.asarray([[car[name] for name in columns] for car in cars],
                          dtype=float).reshape(len(cars), len(columns))

    observed = measurements(test)
    present = np.isfinite(observed)
    valid = present.all(axis=1)
    valid &= np.asarray([car["origin"] in origins for car in test])
    valid &= np.isin(observed[:, 0], (3, 4, 5, 6, 8))
    years = observed[:, 2]
    valid &= (years >= 70) & (years <= 82) & (years == np.floor(years))
    valid &= (observed[:, [1, 3, 4, 5]] > 0).all(axis=1)
    scores = np.where(valid, 0.0, 2.0)

    if train:
        reference = measurements(train)
        low = reference.min(axis=0)
        high = reference.max(axis=0)
        typical = np.median(reference, axis=0)
        spread = np.percentile(reference, 75, axis=0) - np.percentile(
            reference, 25, axis=0
        )

        # Give unseen extremes some room when the training split is small.
        margin = np.maximum.reduce((
            0.15 * spread,
            0.08 * (high - low),
            np.array([1.0, 8.0, 1.0, 100.0, 1.0, 2.0]),
        ))
        filled = np.where(present, observed, typical)
        outside = np.maximum(low - filled, filled - high)
        scores = np.maximum(scores, (outside / margin).max(axis=1))

        if len(train) >= 12:
            def encode_origin(cars):
                return [[car["origin"] == origin for origin in origins]
                        for car in cars]

            train_features = np.column_stack((reference, encode_origin(train)))
            test_features = np.column_stack((filled, encode_origin(test)))
            order = list(range(len(train)))
            random.shuffle(order)
            folds = np.array_split(order, min(5, len(train) // 4))

            # Predict each measurement without using that measurement as an
            # input. Fit the MPG model from the car's other specifications.
            for target, predictors, minimum_error in (
                (0, (1, 2, 3, 4, 6, 7, 8), 1.0),
                (1, (0, 2, 3, 4, 6, 7, 8), 15.0),
                (3, (0, 1, 2, 4, 6, 7, 8), 150.0),
                (4, (0, 1, 2, 3, 6, 7, 8), 1.5),
                (5, (0, 1, 2, 3, 4, 6, 7, 8), 3.0),
            ):
                x_train = train_features[:, predictors]
                y_train = reference[:, target]
                held_out = np.empty(len(train))
                for fold in folds:
                    fitting = np.ones(len(train), dtype=bool)
                    fitting[fold] = False
                    model = ExtraTreesRegressor(
                        n_estimators=64,
                        min_samples_leaf=3,
                        random_state=random.getrandbits(32),
                    )
                    model.fit(x_train[fitting], y_train[fitting])
                    held_out[fold] = model.predict(x_train[fold])

                # Calibrate residuals on cars that each model did not see.
                errors = np.abs(y_train - held_out)
                cutoff = max(
                    minimum_error,
                    float(np.percentile(errors, 98)),
                    3.0 * float(np.median(errors)),
                )
                model.fit(x_train, y_train)
                predicted = model.predict(test_features[:, predictors])
                unexpected = np.abs(filled[:, target] - predicted) / cutoff
                scores = np.maximum(scores, unexpected)

    return {
        "scores": [float(score) for score in scores],
        "flags": [bool(score > 1.0) for score in scores],
    }
