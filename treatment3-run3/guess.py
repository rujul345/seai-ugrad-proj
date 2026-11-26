import random

from sklearn.ensemble import GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG per test car, in the original order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0] * len(test)}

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

    mpg = [car["Mpg+"] for car in train]
    if len(train) == 1 or min(mpg) == max(mpg):
        return {"mpg": [float(mpg[0])] * len(test)}

    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=min(5, max(1, len(train) // 10)),
        random_state=random.getrandbits(32),
    )
    model.fit([features(car) for car in train], mpg)
    predictions = model.predict([features(car) for car in test])
    return {"mpg": [float(value) for value in predictions]}
