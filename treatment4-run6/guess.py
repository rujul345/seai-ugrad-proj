from sklearn.ensemble import ExtraTreesRegressor


def guess(train, test):
    """Return one predicted MPG as a float per test car, in input order."""
    if not test:
        return {"mpg": []}
    if not train:
        raise ValueError("MPG prediction requires at least one training car.")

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

    model = ExtraTreesRegressor(
        n_estimators=256,
        min_samples_leaf=2,
        random_state=0,
    )
    model.fit([features(car) for car in train], [car["Mpg+"] for car in train])
    predictions = model.predict([features(car) for car in test])
    return {"mpg": [float(prediction) for prediction in predictions]}
