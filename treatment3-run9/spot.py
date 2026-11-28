import math
import random

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict


def spot(train, test):
    """Return a suspicion score and flag for each test car, in input order."""
    if not test:
        return {"scores": [], "flags": []}

    discrete = {
        "Clndrs": (3, 4, 5, 6, 8),
        "Model": range(70, 83),
        "origin": (1, 2, 3),
    }
    continuous = ("Volume", "Lbs-", "Acc+", "Mpg+")
    names = tuple(discrete) + continuous
    column = {name: index for index, name in enumerate(names)}
    scores = [0.0] * len(test)

    # Ignore horsepower and car ID. Keep invalid measurements out of the models.
    valid_indices = []
    for index, car in enumerate(test):
        invalid = sum(car[name] not in allowed for name, allowed in discrete.items())
        for name in continuous:
            value = car[name]
            if value is None or not math.isfinite(value) or value <= 0:
                invalid += 1
        if invalid:
            scores[index] = 2.0 + invalid
        else:
            valid_indices.append(index)

    if train and valid_indices:
        reference = np.array([[car[name] for name in names] for car in train], dtype=float)
        candidates = np.array(
            [[test[index][name] for name in names] for index in valid_indices],
            dtype=float,
        )
        suspicion = np.zeros(len(candidates))

        # Allow some extrapolation beyond the observed range. A held-out car
        # can legitimately set a new minimum or maximum.
        range_floors = {"Volume": 20.0, "Lbs-": 250.0, "Acc+": 2.0, "Mpg+": 5.0}
        for name in continuous:
            index = column[name]
            low = reference[:, index].min()
            high = reference[:, index].max()
            allowance = max(range_floors[name], 0.1 * (high - low))
            values = candidates[:, index]
            excess = np.maximum(low - values, values - high)
            suspicion = np.maximum(suspicion, excess / allowance)

        if len(train) >= 12:
            folds = KFold(
                n_splits=5,
                shuffle=True,
                random_state=random.getrandbits(32),
            )
            model = GradientBoostingRegressor(
                n_estimators=120,
                learning_rate=0.05,
                max_depth=2,
                min_samples_leaf=5,
                random_state=random.getrandbits(32),
            )

            # Predict each measurement without using that measurement as input.
            # MPG uses weight and acceleration to compare otherwise similar cars.
            predictors = {
                "Volume": ("Clndrs", "Model", "origin", "Lbs-"),
                "Lbs-": ("Clndrs", "Volume", "Model", "origin"),
                "Acc+": ("Clndrs", "Volume", "Model", "origin", "Lbs-"),
                "Mpg+": ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+"),
            }
            residual_floors = {
                "Volume": 30.0,
                "Lbs-": 350.0,
                "Acc+": 3.0,
                "Mpg+": 7.0,
            }

            def features(rows, inputs):
                encoded = []
                for name in inputs:
                    values = rows[:, column[name]]
                    if name == "origin":
                        encoded.extend(values == origin for origin in discrete[name])
                    else:
                        encoded.append(values)
                return np.column_stack(encoded)

            for name, inputs in predictors.items():
                index = column[name]
                training_features = features(reference, inputs)
                actual = reference[:, index]
                held_out = cross_val_predict(model, training_features, actual, cv=folds)
                residuals = actual - held_out

                # Calibrate high claims and low readings separately so each
                # direction can have a different amount of ordinary variation.
                lower, upper = np.quantile(residuals, (0.015, 0.985))
                floor = residual_floors[name]
                model.fit(training_features, actual)
                predicted = model.predict(features(candidates, inputs))
                errors = candidates[:, index] - predicted
                scaled = np.maximum(
                    errors / max(floor, upper),
                    -errors / max(floor, -lower),
                )
                suspicion = np.maximum(suspicion, scaled)

        for index, score in zip(valid_indices, suspicion):
            scores[index] = float(score)

    return {"scores": scores, "flags": [score > 1.0 for score in scores]}
