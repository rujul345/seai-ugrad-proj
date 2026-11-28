from guess import guess


def race(train, test, baseline):
    """Return MPG predictions from the yard's model and the supplied baseline."""
    model_predictions = guess(train, test)["mpg"]
    baseline_predictions = baseline(train, test)

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(mpg) for mpg in baseline_predictions],
    }
