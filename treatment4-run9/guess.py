import random

from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG per test car, in the original test order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0] * len(test)}

    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            int(car["origin"] == 1),
            int(car["origin"] == 2),
            int(car["origin"] == 3),
        ]

    train_features = [features(car) for car in train]
    test_features = [features(car) for car in test]
    mpg = [car["Mpg+"] for car in train]

    boosting = GradientBoostingRegressor(
        n_estimators=160,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=4,
        random_state=random.randrange(2**32),
    )
    trees = ExtraTreesRegressor(
        n_estimators=256,
        min_samples_leaf=3,
        random_state=random.randrange(2**32),
    )
    boosting.fit(train_features, mpg)
    trees.fit(train_features, mpg)

    # A predicted MPG of 30.0 or higher meets the minimum requirement.
    return {
        "mpg": [
            float((boosted + averaged) / 2)
            for boosted, averaged in zip(
                boosting.predict(test_features), trees.predict(test_features)
            )
        ]
    }
