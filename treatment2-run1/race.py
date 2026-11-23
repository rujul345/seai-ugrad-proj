from guess import guess as _guess


def race(train, test, baseline):
    """Return the model and baseline Mpg predictions in test order."""
    model_predictions = _guess(train, test)["mpg"]
    baseline_predictions = [float(value) for value in baseline(train, test)]
    return {
        "model_predictions": model_predictions,
        "baseline_predictions": baseline_predictions,
    }