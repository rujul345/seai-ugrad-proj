import random

from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    model_predictions = []

    if test:
        targets = [car["Mpg+"] for car in train]
        if not targets:
            model_predictions = [30.0] * len(test)
        elif min(targets) == max(targets):
            model_predictions = [float(targets[0])] * len(test)
        else:
            def features(car):
                origin = car["origin"]
                return [
                    car["Clndrs"],
                    car["Volume"],
                    car["Model"],
                    origin == 1,
                    origin == 2,
                    origin == 3,
                ]

            train_features = [features(car) for car in train]
            test_features = [features(car) for car in test]

            trees = ExtraTreesRegressor(
                n_estimators=320,
                min_samples_leaf=min(3, max(1, len(train) // 4)),
                random_state=random.randrange(2**32),
            )
            boosting = GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.04,
                max_depth=3,
                min_samples_leaf=min(4, max(1, len(train) // 4)),
                loss="huber",
                random_state=random.randrange(2**32),
            )
            trees.fit(train_features, targets)
            boosting.fit(train_features, targets)

            model_predictions = [
                float((tree_mpg + boosted_mpg) / 2)
                for tree_mpg, boosted_mpg in zip(
                    trees.predict(test_features),
                    boosting.predict(test_features),
                )
            ]

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(mpg) for mpg in baseline(train, test)],
    }
