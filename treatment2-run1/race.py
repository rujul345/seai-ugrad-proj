from guess import guess as _guess


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    model_predictions = _guess(train, test)["mpg"]
    baseline_predictions = baseline(train, test)
    return {
        "model_predictions": model_predictions,
        "baseline_predictions": baseline_predictions,
    }
