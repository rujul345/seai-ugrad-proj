from sklearn.ensemble import GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG per test car, in test order.

    A prediction of 30.0 or higher meets the minimum MPG requirement.
    """
    if not test:
        return {"mpg": []}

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
        n_estimators=180,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=5,
        random_state=0,
    )
    model.fit([features(car) for car in train], [car["Mpg+"] for car in train])
    predictions = model.predict([features(car) for car in test])
    return {"mpg": [float(prediction) for prediction in predictions]}
