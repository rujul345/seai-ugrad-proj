import random

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    targets = [car["Mpg+"] for car in train]

    if not test:
        predictions = []
    elif not targets:
        predictions = [0.0] * len(test)
    elif min(targets) == max(targets):
        predictions = [float(targets[0])] * len(test)
    else:
        def features(car):
            return [
                car["Clndrs"],
                car["Volume"],
                car["Model"],
                *(int(car["origin"] == origin) for origin in (1, 2, 3)),
            ]

        training = np.asarray([features(car) for car in train], dtype=float)
        testing = np.asarray([features(car) for car in test], dtype=float)

        def smooth_features(rows):
            # Log displacement captures a curved MPG response, and its
            # interaction with model year lets the year trend vary by engine size.
            displacement = np.log1p(rows[:, 1])
            year = rows[:, 2] - 76
            return np.column_stack(
                (rows, displacement, displacement * year, year ** 2)
            )

        scaler = StandardScaler()
        linear_training = scaler.fit_transform(smooth_features(training))
        linear_testing = scaler.transform(smooth_features(testing))
        smooth = Ridge(alpha=8.0).fit(linear_training, targets)
        estimates = smooth.predict(linear_testing)

        if len(train) >= 12:
            # Blend a smooth trend with trees that capture local differences.
            trees = GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.04,
                max_depth=3,
                min_samples_leaf=min(5, max(2, len(train) // 20)),
                random_state=random.getrandbits(32),
            )
            trees.fit(training, targets)
            estimates = 0.7 * trees.predict(testing) + 0.3 * estimates

        predictions = np.clip(estimates, min(targets), max(targets)).tolist()

    return {
        "model_predictions": predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
