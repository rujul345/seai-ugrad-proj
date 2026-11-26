from guess import guess


def race(train, test, baseline):
    """Return the system and baseline MPG predictions in test order."""
    model_predictions = guess(train, test)["mpg"]
    baseline_predictions = [float(value) for value in baseline(train, test)]
    return {
        "model_predictions": model_predictions,
        "baseline_predictions": baseline_predictions,
    }
