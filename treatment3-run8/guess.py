from random import randrange

from sklearn.ensemble import GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG per test car, in input order.

    A prediction of at least 30.0 meets the minimum MPG requirement.
    """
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
    if min(mpg) == max(mpg):
        return {"mpg": [float(mpg[0])] * len(test)}

    model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=5,
        random_state=randrange(2**32),
    )
    model.fit([features(car) for car in train], mpg)
    predictions = model.predict([features(car) for car in test])
    return {"mpg": [float(prediction) for prediction in predictions]}
