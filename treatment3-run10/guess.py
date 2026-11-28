import random

from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG per test car, in test order."""
    if not test:
        return {"mpg": []}

    def features(car):
        origin = car["origin"]
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            int(origin == 1),
            int(origin == 2),
            int(origin == 3),
        ]

    train_features = [features(car) for car in train]
    test_features = [features(car) for car in test]
    mpg = [car["Mpg+"] for car in train]

    boosted = GradientBoostingRegressor(
        n_estimators=160,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=4,
        random_state=random.randrange(2**32),
    )
    trees = ExtraTreesRegressor(
        n_estimators=256,
        min_samples_leaf=3,
        random_state=random.randrange(2**32),
    )

    boosted.fit(train_features, mpg)
    trees.fit(train_features, mpg)
    return {
        "mpg": [
            float((a + b) / 2)
            for a, b in zip(
                boosted.predict(test_features), trees.predict(test_features)
            )
        ]
    }
