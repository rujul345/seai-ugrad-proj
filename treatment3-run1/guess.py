import random

from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG per test car, in the same order as test."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [30.0 for _ in test]}

    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            int(car["origin"] == 2),
            int(car["origin"] == 3),
        ]

    train_features = [features(car) for car in train]
    test_features = [features(car) for car in test]
    mpg = [car["Mpg+"] for car in train]

    if min(mpg) == max(mpg):
        return {"mpg": [float(mpg[0]) for _ in test]}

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
    trees.fit(train_features, mpg)
    boosting.fit(train_features, mpg)

    return {
        "mpg": [
            float((tree_mpg + boosted_mpg) / 2)
            for tree_mpg, boosted_mpg in zip(
                trees.predict(test_features), boosting.predict(test_features)
            )
        ]
    }
