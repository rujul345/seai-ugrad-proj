import math
import random
from statistics import median

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge


def race(train, test, baseline):
    """Return the model and baseline MPG predictions in test order."""
    if not test:
        predictions = []
    elif not train:
        predictions = [30.0] * len(test)
    elif len(train) == 1:
        predictions = [float(train[0]["Mpg+"])] * len(test)
    else:
        numeric = ("Clndrs", "Volume", "Model")
        defaults = [median(car[name] for car in train) for name in numeric]

        def features(car):
            cylinders, volume, year = [
                default if car[name] is None else car[name]
                for name, default in zip(numeric, defaults)
            ]
            return [
                (cylinders - 4.0) / 4.0,
                math.log(max(volume, 1.0) / 100.0),
                (year - 76.0) / 6.0,
                0.4 * (car["origin"] == 1),
                0.4 * (car["origin"] == 2),
                0.4 * (car["origin"] == 3),
            ]

        training_features = [features(car) for car in train]
        test_features = [features(car) for car in test]
        mpg = [car["Mpg+"] for car in train]

        trees = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.04,
            max_depth=2,
            min_samples_leaf=5,
            random_state=random.getrandbits(32),
        )
        trees.fit(training_features, mpg)

        # Blend tree splits with a smooth estimate across model years and sizes.
        mean_mpg = math.fsum(mpg) / len(mpg)
        smooth = KernelRidge(alpha=0.35, kernel="rbf", gamma=0.7)
        smooth.fit(training_features, [value - mean_mpg for value in mpg])
        predictions = [
            float(0.55 * tree_mpg + 0.45 * (mean_mpg + adjustment))
            for tree_mpg, adjustment in zip(
                trees.predict(test_features), smooth.predict(test_features)
            )
        ]

    return {
        "model_predictions": predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
