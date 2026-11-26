import random

from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG float per test car, in input order.

    A prediction of at least 30.0 meets the fuel-efficiency requirement.
    """
    if not test:
        return {"mpg": []}
    if not train:
        raise ValueError("MPG prediction requires at least one training car")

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

    mpg = [car["Mpg+"] for car in train]
    if min(mpg) == max(mpg):
        return {"mpg": [float(mpg[0])] * len(test)}

    train_features = [features(car) for car in train]
    test_features = [features(car) for car in test]
    trees = ExtraTreesRegressor(
        n_estimators=256,
        min_samples_leaf=3,
        random_state=random.getrandbits(32),
    )
    boosting = GradientBoostingRegressor(
        n_estimators=120,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=5,
        random_state=random.getrandbits(32),
    )
    trees.fit(train_features, mpg)
    boosting.fit(train_features, mpg)
    predictions = (trees.predict(test_features) + boosting.predict(test_features)) / 2
    return {"mpg": [float(value) for value in predictions]}
