import random

from sklearn.ensemble import GradientBoostingRegressor


def guess(train, test):
    """Predict MPG from the input features, in the original test order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [30.0] * len(test)}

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
        n_estimators=150,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=5,
        random_state=random.randrange(2**32),
    )
    model.fit([features(car) for car in train], [car["Mpg+"] for car in train])
    predictions = model.predict([features(car) for car in test])
    return {"mpg": [float(prediction) for prediction in predictions]}
