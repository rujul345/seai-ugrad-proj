from sklearn.ensemble import GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG per test car in input order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [30.0 for _ in test]}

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

    # A car meets the fuel-efficiency requirement if its prediction is >= 30.
    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=5,
        random_state=0,
    )
    model.fit([features(car) for car in train], [car["Mpg+"] for car in train])
    return {"mpg": [float(mpg) for mpg in model.predict([features(car) for car in test])]}
