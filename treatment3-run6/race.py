import random
from statistics import median

from sklearn.ensemble import GradientBoostingRegressor


def race(train, test, baseline):
    """Return the model's and the supplied baseline's MPG predictions."""
    if not test:
        model_predictions = []
    elif not train:
        model_predictions = [30.0] * len(test)
    else:
        numeric_inputs = ("Clndrs", "Volume", "Model")
        typical_values = [
            median(car[name] for car in train) for name in numeric_inputs
        ]

        def features(car):
            numeric_values = [
                typical if car[name] is None else car[name]
                for name, typical in zip(numeric_inputs, typical_values)
            ]
            return numeric_values + [
                car["origin"] == origin for origin in (1, 2, 3)
            ]

        model = GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=min(5, max(1, len(train) // 10)),
            random_state=random.randrange(2**32),
        )
        model.fit(
            [features(car) for car in train],
            [car["Mpg+"] for car in train],
        )
        model_predictions = [
            float(prediction)
            for prediction in model.predict([features(car) for car in test])
        ]

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [
            float(prediction) for prediction in baseline(train, test)
        ],
    }
