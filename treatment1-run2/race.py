from guess import guess


def race(train, test, baseline):
    """Return the yard's MPG predictions and the supplied baseline's predictions."""
    model_predictions = guess(train, test)["mpg"]
    baseline_predictions = baseline(train, test)
    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(mpg) for mpg in baseline_predictions],
    }
