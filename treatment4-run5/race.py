import random

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from guess import guess


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    boosted = guess(train, test)["mpg"]
    model_predictions = boosted

    if train and test:
        def features(car):
            return [
                car["Clndrs"],
                car["Volume"],
                car["Model"],
                car["origin"] == 1,
                car["origin"] == 2,
                car["origin"] == 3,
            ]

        train_features = [features(car) for car in train]
        test_features = [features(car) for car in test]
        mpg = [car["Mpg+"] for car in train]

        forest = ExtraTreesRegressor(
            n_estimators=256,
            min_samples_leaf=3,
            random_state=random.randrange(2**32),
        )
        forest.fit(train_features, mpg)

        smooth = make_pipeline(
            StandardScaler(),
            SVR(C=20.0, epsilon=0.8, gamma=0.08),
        )
        smooth.fit(train_features, mpg)

        # Combine local tree estimates with a smooth trend across features.
        model_predictions = [
            float(0.50 * boost + 0.25 * trees + 0.25 * trend)
            for boost, trees, trend in zip(
                boosted,
                forest.predict(test_features),
                smooth.predict(test_features),
            )
        ]

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
