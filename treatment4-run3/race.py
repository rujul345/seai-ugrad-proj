from guess import guess as _guess


def race(train, test, baseline):
    """Return the system's and baseline's MPG predictions in test order."""
    model_predictions = _guess(train, test)["mpg"]
    baseline_predictions = [float(value) for value in baseline(train, test)]
    return {
        "model_predictions": model_predictions,
        "baseline_predictions": baseline_predictions,
    }
