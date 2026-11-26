import random

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import rbf_kernel


def race(train, test, baseline):
    """Return the model and baseline MPG predictions in test order."""
    if not test:
        predictions = []
    elif not train:
        predictions = [0.0] * len(test)
    else:
        mpg = np.asarray([car["Mpg+"] for car in train], dtype=float)
        if np.all(mpg == mpg[0]):
            predictions = [float(mpg[0])] * len(test)
        else:
            def encode(cars):
                return np.asarray([
                    [
                        car["Clndrs"],
                        car["Volume"],
                        car["Model"],
                        int(car["origin"] == 1),
                        int(car["origin"] == 2),
                        int(car["origin"] == 3),
                    ]
                    for car in cars
                ], dtype=float)

            training = encode(train)
            incoming = encode(test)

            boosted = GradientBoostingRegressor(
                n_estimators=180,
                learning_rate=0.04,
                max_depth=3,
                min_samples_leaf=min(5, max(1, len(train) // 4)),
                random_state=random.randrange(2**32),
            )
            boosted.fit(training, mpg)

            # Smooth across nearby engine sizes and model years while
            # sharing information across cylinder counts and origins.
            def smooth_features(features):
                cylinders, volume, year = features[:, :3].T
                return np.column_stack((
                    (cylinders - 4) / 4,
                    (np.log1p(volume) - np.log(151)) / 0.6,
                    (year - 76) / 6,
                    0.45 * features[:, 3:],
                ))

            def similarity(left, right):
                return left @ right.T + rbf_kernel(left, right, gamma=0.5)

            smooth_train = smooth_features(training)
            smooth_test = smooth_features(incoming)
            mean_mpg = mpg.mean()
            smooth = KernelRidge(alpha=0.2, kernel="precomputed")
            smooth.fit(similarity(smooth_train, smooth_train), mpg - mean_mpg)
            smooth_mpg = mean_mpg + smooth.predict(
                similarity(smooth_test, smooth_train)
            )

            blended = 0.55 * boosted.predict(incoming) + 0.45 * smooth_mpg
            predictions = [float(value) for value in blended]

    return {
        "model_predictions": predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
