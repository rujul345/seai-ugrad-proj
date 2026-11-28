from guess import guess


def race(train, test, baseline):
    """Compare the yard's MPG predictor with the supplied baseline in test order."""
    model_predictions = [float(mpg) for mpg in guess(train, test)["mpg"]]
    baseline_predictions = [float(mpg) for mpg in baseline(train, test)]
    return {
        "model_predictions": model_predictions,
        "baseline_predictions": baseline_predictions,
    }
