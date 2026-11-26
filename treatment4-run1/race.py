from math import log1p
from statistics import median

from sklearn.linear_model import Ridge

from guess import guess


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    model_predictions = []
    if test:
        if not train:
            model_predictions = [0.0] * len(test)
        else:
            numeric_features = ("Clndrs", "Volume", "Model")
            defaults = {
                name: median(car[name] for car in train)
                for name in numeric_features
            }
            test_features = [
                {
                    **car,
                    **{
                        name: defaults[name] if car[name] is None else car[name]
                        for name in numeric_features
                    },
                }
                for car in test
            ]

            def features(car):
                # Log displacement captures the diminishing effect of engine size.
                displacement = log1p(car["Volume"]) - 5.0
                year = (car["Model"] - 76) / 6.0
                return [
                    (car["Clndrs"] - 4) / 2.0,
                    displacement,
                    year,
                    car["origin"] == 2,
                    car["origin"] == 3,
                    displacement * year,
                ]

            smooth_model = Ridge(alpha=2.0)
            smooth_model.fit(
                [features(car) for car in train],
                [car["Mpg+"] for car in train],
            )
            smooth_predictions = smooth_model.predict(
                [features(car) for car in test_features]
            )
            tree_predictions = guess(train, test_features)["mpg"]
            model_predictions = [
                float(0.6 * tree + 0.4 * smooth)
                for tree, smooth in zip(tree_predictions, smooth_predictions)
            ]

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [
            float(prediction) for prediction in baseline(train, test)
        ],
    }
