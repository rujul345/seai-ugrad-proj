from statistics import median, mode

from guess import guess


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    model_test = test
    if train:
        defaults = {}
        for name in ("Clndrs", "Volume", "Model", "origin"):
            if any(car[name] is None for car in test):
                summarize = mode if name == "origin" else median
                defaults[name] = summarize(car[name] for car in train)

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
    baseline_predictions = baseline(train, test)
    return {
        "model_predictions": [float(mpg) for mpg in model_predictions],
        "baseline_predictions": [float(mpg) for mpg in baseline_predictions],
    }
