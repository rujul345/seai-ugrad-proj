from guess import guess


def race(train, test, baseline):
    """Return the yard model's and the supplied baseline's MPG predictions."""
    model_predictions = guess(train, test)["mpg"]
    baseline_predictions = baseline(train, test)
    return {
        "model_predictions": [float(mpg) for mpg in model_predictions],
        "baseline_predictions": [float(mpg) for mpg in baseline_predictions],
    }
