import ezr
from guess import guess


def race(train, test, baseline):
    """Return the yard model's and baseline's MPG predictions in test order."""
    model_predictions = guess(train, test)["mpg"]
    baseline_predictions = baseline(train, test)

    return {
        "model_predictions": [float(value) for value in model_predictions],
        "baseline_predictions": [float(value) for value in baseline_predictions],
    }
