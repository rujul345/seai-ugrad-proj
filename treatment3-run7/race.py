import random
from statistics import median

from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def race(train, test, baseline):
    """Return the model's and baseline's MPG predictions in test order."""
    if not test:
        model_predictions = []
    elif not train:
        model_predictions = [0.0] * len(test)
    else:
        numeric_columns = ("Clndrs", "Volume", "Model")
        fill_values = [median(car[column] for car in train)
                       for column in numeric_columns]

        def features(car):
            numeric = [
                fill if car[column] is None else car[column]
                for column, fill in zip(numeric_columns, fill_values)
            ]
            return numeric + [int(car["origin"] == origin) for origin in (1, 2, 3)]

        training_features = [features(car) for car in train]
        test_features = [features(car) for car in test]
        mpg = [car["Mpg+"] for car in train]

        boosting = GradientBoostingRegressor(
            n_estimators=160,
            learning_rate=0.04,
            max_depth=2,
            min_samples_leaf=5,
            random_state=random.getrandbits(32),
        )
        trees = ExtraTreesRegressor(
            n_estimators=200,
            min_samples_leaf=3,
            random_state=random.getrandbits(32),
        )
        boosting.fit(training_features, mpg)
        trees.fit(training_features, mpg)
        predictions = (
            0.7 * boosting.predict(test_features)
            + 0.3 * trees.predict(test_features)
        )
        model_predictions = [float(value) for value in predictions]

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
