from random import randrange

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge


def race(train, test, baseline):
    """Return MPG predictions from the model and the supplied baseline."""
    mpg = [float(car["Mpg+"]) for car in train]

    if not test:
        model_predictions = []
    elif not mpg:
        model_predictions = [0.0] * len(test)
    elif min(mpg) == max(mpg):
        model_predictions = [mpg[0]] * len(test)
    else:
        def features(cars):
            return np.asarray([
                [
                    car["Clndrs"],
                    car["Volume"],
                    car["Model"],
                    car["origin"] == 2,
                    car["origin"] == 3,
                ]
                for car in cars
            ], dtype=float)

        def trend_features(rows):
            cylinders = (rows[:, 0] - 4.0) / 2.0
            engine_size = np.log1p(rows[:, 1]) - np.log1p(150.0)
            year = (rows[:, 2] - 76.0) / 6.0
            return np.column_stack((
                cylinders,
                engine_size,
                year,
                rows[:, 3:],
                engine_size ** 2,
                engine_size * year,
                year ** 2,
            ))

        train_features = features(train)
        test_features = features(test)

        # Fit the broad MPG trends, then learn local departures from them.
        trend = Ridge(alpha=3.0)
        trend_train = trend_features(train_features)
        trend.fit(trend_train, mpg)
        predictions = trend.predict(trend_features(test_features))

        if len(train) >= 20:
            residuals = mpg - trend.predict(trend_train)
            correction = GradientBoostingRegressor(
                n_estimators=160,
                learning_rate=0.035,
                max_depth=2,
                min_samples_leaf=5,
                random_state=randrange(2**32),
            )
            correction.fit(train_features, residuals)
            predictions += correction.predict(test_features)

        model_predictions = predictions.tolist()

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
