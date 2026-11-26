import random

from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            int(car["origin"] == 2),
            int(car["origin"] == 3),
        ]

    if not test:
        predictions = []
    elif not train:
        predictions = [30.0] * len(test)
    else:
        mpg = [car["Mpg+"] for car in train]
        if min(mpg) == max(mpg):
            predictions = [float(mpg[0])] * len(test)
        else:
            training_features = [features(car) for car in train]
            test_features = [features(car) for car in test]
            trees = ExtraTreesRegressor(
                n_estimators=256,
                min_samples_leaf=3,
                random_state=random.randrange(2**32),
            )
            boosting = GradientBoostingRegressor(
                n_estimators=120,
                learning_rate=0.04,
                max_depth=2,
                min_samples_leaf=5,
                random_state=random.randrange(2**32),
            )
            trees.fit(training_features, mpg)
            boosting.fit(training_features, mpg)
            predictions = [
                float((tree_mpg + boosted_mpg) / 2)
                for tree_mpg, boosted_mpg in zip(
                    trees.predict(test_features), boosting.predict(test_features)
                )
            ]

    return {
        "model_predictions": predictions,
        "baseline_predictions": [float(mpg) for mpg in baseline(train, test)],
    }
