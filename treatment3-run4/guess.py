from sklearn.ensemble import GradientBoostingRegressor


def guess(train, test):
    """train: cars, all columns known. test: cars, features only. Return
    {"mpg": [...]}: one predicted Mpg (a float) per test car, in the same
    order as test."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [30.0] * len(test)}

    numeric_columns = ("Clndrs", "Volume", "Model")
    defaults = {}
    for column in numeric_columns:
        values = [car[column] for car in train if car[column] is not None]
        defaults[column] = sum(values) / len(values) if values else 0.0

    def features(car):
        numeric = [
            car[column] if car[column] is not None else defaults[column]
            for column in numeric_columns
        ]
        return numeric + [int(car["origin"] == origin) for origin in (1, 2, 3)]

    model = GradientBoostingRegressor(
        n_estimators=160,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=4,
        random_state=0,
    )
    model.fit([features(car) for car in train], [car["Mpg+"] for car in train])
    return {"mpg": [float(value) for value in model.predict([features(car) for car in test])]}
