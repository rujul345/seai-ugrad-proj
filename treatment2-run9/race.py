from math import log

from guess import guess


def _features(car):
    """Encode engine size, model year, cylinders, and symbolic origin."""
    volume = car["Volume"]
    year = car["Model"]
    cylinders = car["Clndrs"]
    origin = car["origin"]

    engine = log(volume / 150.0) if volume is not None and volume > 0 else 0.0
    year = (year - 76.0) / 4.0 if year is not None else 0.0
    cylinders = (cylinders - 4.0) / 4.0 if cylinders is not None else 0.0
    europe = float(origin == 2)
    japan = float(origin == 3)

    return (
        1.0,
        engine,
        year,
        cylinders,
        europe,
        japan,
        engine ** 2,
        year ** 2,
        engine * year,
        cylinders * year,
        engine * europe,
        engine * japan,
        year * europe,
        year * japan,
        max(0.0, year),
    )


def _fit_ridge(train):
    """Fit a regularized regression without penalizing the intercept."""
    size = len(_features(train[0]))
    system = [[0.0] * (size + 1) for _ in range(size)]

    for car in train:
        features = _features(car)
        mpg = car["Mpg+"]
        for i, value in enumerate(features):
            row = system[i]
            for j, other in enumerate(features):
                row[j] += value * other
            row[-1] += value * mpg

    for i in range(1, size):
        system[i][i] += 1.0

    # The ridge penalty makes the system positive definite when train is nonempty.
    for i, row in enumerate(system):
        pivot = row[i]
        for j in range(i, size + 1):
            row[j] /= pivot
        for lower in system[i + 1:]:
            factor = lower[i]
            for j in range(i, size + 1):
                lower[j] -= factor * row[j]

    coefficients = [0.0] * size
    for i in range(size - 1, -1, -1):
        row = system[i]
        coefficients[i] = row[-1] - sum(
            row[j] * coefficients[j] for j in range(i + 1, size)
        )
    return coefficients


def race(train, test, baseline):
    """Return this model's MPG predictions and the baseline's in test order."""
    predictions = guess(train, test)["mpg"]

    if train and test:
        coefficients = _fit_ridge(train)
        low = min(car["Mpg+"] for car in train)
        high = max(car["Mpg+"] for car in train)

        for i, car in enumerate(test):
            if any(car[name] is None for name in ("Volume", "Model", "Clndrs", "origin")):
                continue

            regression = sum(
                coefficient * value
                for coefficient, value in zip(coefficients, _features(car))
            )
            blended = 0.75 * regression + 0.25 * predictions[i]
            predictions[i] = float(max(low, min(high, blended)))

    return {
        "model_predictions": predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
