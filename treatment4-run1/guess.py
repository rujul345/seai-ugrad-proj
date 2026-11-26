import random

from sklearn.ensemble import GradientBoostingRegressor


def guess(train, test):
    """Return one predicted MPG per test car in the original order.

    A prediction of at least 30.0 MPG meets the minimum requirement.
    """
    if not test:
        return {"mpg": []}

    def features(car):
        origin = car["origin"]
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            origin == 1,
            origin == 2,
            origin == 3,
        ]

    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=3,
        random_state=random.randrange(2**32),
    )
    model.fit([features(car) for car in train], [car["Mpg+"] for car in train])
    predictions = model.predict([features(car) for car in test])
    return {"mpg": [float(prediction) for prediction in predictions]}
