from statistics import median

from guess import guess


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    model_test = test
    if train:
        defaults = {
            name: median(car[name] for car in train)
            for name in ("Clndrs", "Volume", "Model")
            if any(car[name] is None for car in test)
        }
        if defaults:
            model_test = [
                {
                    **car,
                    **{
                        name: value
                        for name, value in defaults.items()
                        if car[name] is None
                    },
                }
                for car in test
            ]

    model_predictions = guess(train, model_test)["mpg"]
    baseline_predictions = [float(prediction) for prediction in baseline(train, test)]
    return {
        "model_predictions": model_predictions,
        "baseline_predictions": baseline_predictions,
    }
