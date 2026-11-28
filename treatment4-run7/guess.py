import random

from sklearn.ensemble import ExtraTreesRegressor


def guess(train, test):
    """train: cars, all columns known. test: cars, features only. Return
    {"mpg": [...]}: one predicted Mpg (a float) per test car, in the same
    order as test.
    """
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    numeric_columns = ("Clndrs", "Volume", "Model")

    def features(car):
        numeric = [
            car[column] if car[column] is not None else -1.0
            for column in numeric_columns
        ]
        origin = car["origin"]
        return numeric + [int(origin == code) for code in (1, 2, 3)]

    model = ExtraTreesRegressor(
        n_estimators=256,
        min_samples_leaf=2,
        random_state=random.randrange(2**32),
    )
    model.fit(
        [features(car) for car in train],
        [car["Mpg+"] for car in train],
    )
    predictions = model.predict([features(car) for car in test])
    return {"mpg": [float(prediction) for prediction in predictions]}
