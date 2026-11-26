from guess import guess


def race(train, test, baseline):
    """Return the system's and the baseline's MPG predictions in test order."""
    model_predictions = guess(train, test)["mpg"]
    baseline_predictions = [float(prediction) for prediction in baseline(train, test)]
    return {
        "model_predictions": model_predictions,
        "baseline_predictions": baseline_predictions,
    }
