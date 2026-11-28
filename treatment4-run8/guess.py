from sklearn.ensemble import GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG per test car, in the same order as test."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [30.0 for _ in test]}

    def features(car):
        origin = car["origin"]
        return (
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            int(origin == 1),
            int(origin == 2),
            int(origin == 3),
        )

    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=4,
        max_features=None,
    )
    model.fit([features(car) for car in train], [car["Mpg+"] for car in train])
    predictions = model.predict([features(car) for car in test])

    # A predicted MPG of at least 30 meets the minimum requirement.
    return {"mpg": [float(prediction) for prediction in predictions]}
