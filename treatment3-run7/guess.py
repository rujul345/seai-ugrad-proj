from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG per test car, in the same order as test."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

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
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=5,
        random_state=0,
    )
    trees = ExtraTreesRegressor(
        n_estimators=200,
        min_samples_leaf=3,
        random_state=0,
    )

    boosting.fit(train_features, mpg)
    trees.fit(train_features, mpg)

    predictions = (
        0.7 * boosting.predict(test_features)
        + 0.3 * trees.predict(test_features)
    )
    return {"mpg": [float(prediction) for prediction in predictions]}
