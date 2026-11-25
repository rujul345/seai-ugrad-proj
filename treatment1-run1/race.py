from guess import guess


def race(train, test, baseline):
    """Return MPG predictions from the yard model and the supplied baseline."""
    model_predictions = guess(train, test)["mpg"]
    baseline_predictions = [float(value) for value in baseline(train, test)]

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": baseline_predictions,
    }
