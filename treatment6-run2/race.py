from guess import guess


def race(train, test, baseline):
    """Return the yard model's and the supplied baseline's MPG predictions."""
    model_predictions = guess(train, test)["mpg"]
    baseline_predictions = baseline(train, test)

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(value) for value in baseline_predictions],
    }
