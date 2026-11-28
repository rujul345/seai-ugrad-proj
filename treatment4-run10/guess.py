from sklearn.ensemble import GradientBoostingRegressor


def _features(car):
    origin = car["origin"]
    return [
        car["Clndrs"],
        car["Volume"],
        car["Model"],
        int(origin == 1),
        int(origin == 2),
        int(origin == 3),
    ]


def guess(train, test):
    """Return MPG estimates in test order. An estimate of 30 or more meets the requirement."""
    if not test:
        return {"mpg": []}

    targets = [float(car["Mpg+"]) for car in train]
    if not targets:
        return {"mpg": [0.0] * len(test)}
    if len(targets) == 1:
        return {"mpg": targets * len(test)}

    model = GradientBoostingRegressor(
        n_estimators=180,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=3,
        random_state=0,
    )
    model.fit([_features(car) for car in train], targets)
    return {"mpg": model.predict([_features(car) for car in test]).tolist()}
