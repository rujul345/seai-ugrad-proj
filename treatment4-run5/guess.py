import random

from sklearn.ensemble import GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG per test car, in input order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0] * len(test)}

    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            car["origin"] == 1,
            car["origin"] == 2,
            car["origin"] == 3,
        ]

    model = GradientBoostingRegressor(
        n_estimators=160,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=5,
        random_state=random.randrange(2**32),
    )
    model.fit([features(car) for car in train], [car["Mpg+"] for car in train])
    predictions = model.predict([features(car) for car in test])

    # A prediction of 30.0 or higher meets the minimum MPG requirement.
    return {"mpg": [float(prediction) for prediction in predictions]}
