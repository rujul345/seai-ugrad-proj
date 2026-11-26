import random

from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG per test car, in input order.

    A prediction of at least 30 MPG meets the fuel-efficiency requirement.
    """
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [30.0 for _ in test]}

    targets = [car["Mpg+"] for car in train]
    if min(targets) == max(targets):
        return {"mpg": [float(targets[0]) for _ in test]}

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

    trees = ExtraTreesRegressor(
        n_estimators=320,
        min_samples_leaf=3,
        random_state=random.randrange(2**32),
    )
    boosting = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=4,
        loss="huber",
        random_state=random.randrange(2**32),
    )

    trees.fit(train_features, targets)
    boosting.fit(train_features, targets)

    return {
        "mpg": [
            float((tree_mpg + boosted_mpg) / 2)
            for tree_mpg, boosted_mpg in zip(
                trees.predict(test_features), boosting.predict(test_features)
            )
        ]
    }
