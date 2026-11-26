from sklearn.ensemble import GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG per test car, in test order."""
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

    model = GradientBoostingRegressor(
        n_estimators=160,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=4,
        random_state=0,
    )
    model.fit([features(car) for car in train], [car["Mpg+"] for car in train])
    predictions = model.predict([features(car) for car in test])

    # A predicted MPG of 30 or more meets the minimum requirement.
    return {"mpg": [float(prediction) for prediction in predictions]}
