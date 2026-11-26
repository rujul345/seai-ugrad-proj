from math import log1p
from random import randrange
from statistics import median

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import rbf_kernel


def race(train, test, baseline):
    """Return the model and baseline MPG predictions in test order."""
    if not test:
        predictions = []
    elif not train:
        predictions = [30.0] * len(test)
    else:
        columns = ("Clndrs", "Volume", "Model")
        defaults = []
        for column in columns:
            known = [car[column] for car in train if car[column] is not None]
            defaults.append(median(known) if known else 0.0)

        def encode(cars):
            rows = []
            for car in cars:
                cylinders, volume, year = (
                    default if car[column] is None else car[column]
                    for column, default in zip(columns, defaults)
                )
                rows.append([
                    cylinders / 2.0,
                    log1p(volume) / 0.4,
                    (year - 76.0) / 4.0,
                    *(0.5 * (car["origin"] == origin) for origin in (1, 2, 3)),
                ])
            return np.asarray(rows, dtype=float)

        features = encode(train)
        incoming = encode(test)
        mpg = np.asarray([car["Mpg+"] for car in train], dtype=float)
        average = mpg.mean()

        # Combine a global trend with smooth adjustments for similar cars.
        center = features.mean(axis=0)

        def similarity(left, right):
            return (
                rbf_kernel(left, right, gamma=0.35)
                + 0.25 * ((left - center) @ (right - center).T)
            )

        smooth = KernelRidge(alpha=0.35, kernel="precomputed")
        smooth.fit(similarity(features, features), mpg - average)
        estimates = average + smooth.predict(similarity(incoming, features))

        # Shallow trees capture changes in MPG across engine and year groups.
        if len(train) >= 20:
            trees = GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.045,
                max_depth=2,
                min_samples_leaf=5,
                random_state=randrange(2**32),
            )
            trees.fit(features, mpg)
            estimates = 0.65 * estimates + 0.35 * trees.predict(incoming)

        predictions = [float(value) for value in estimates]

    return {
        "model_predictions": predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
