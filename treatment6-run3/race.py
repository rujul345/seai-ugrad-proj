from guess import guess


def race(train, test, baseline):
    """Return the system's and baseline's MPG predictions in test order."""
    model_predictions = guess(train, test)["mpg"]
    baseline_predictions = baseline(train, test)
    return {
        "model_predictions": [float(mpg) for mpg in model_predictions],
        "baseline_predictions": [float(mpg) for mpg in baseline_predictions],
    }
