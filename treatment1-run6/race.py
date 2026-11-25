from math import exp, log, sqrt


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    if train and test:
        model_predictions = _predict_mpg(train, test)
    else:
        model_predictions = [0.0 for _ in test]

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }


def _profile(car):
    return (
        log(car["Volume"] / 150.0),
        (car["Model"] - 76.0) / 5.0,
        car["Clndrs"],
        car["origin"],
    )


def _kernel(left, right):
    volume, year, cylinders, origin = left
    other_volume, other_year, other_cylinders, other_origin = right

    volume_gap = (volume - other_volume) / 0.4
    year_gap = year - other_year
    distance = volume_gap ** 2 + year_gap ** 2
    same_cylinders = cylinders == other_cylinders
    same_origin = origin == other_origin

    # Share the overall displacement and year trends across all cars, with
    # additional flexibility for cars of the same origin or cylinder count.
    trend = 0.6 * volume * other_volume + 0.4 * year * other_year
    smooth = exp(-0.5 * distance) * (
        0.65 + 0.20 * same_cylinders + 0.15 * same_origin
    )
    local = 0.30 * exp(-2.0 * distance) * (
        0.5 + 0.5 * (same_cylinders and same_origin)
    )
    return trend + smooth + local


def _predict_mpg(train, test):
    profiles = [_profile(car) for car in train]
    targets = [car["Mpg+"] for car in train]
    count = len(targets)
    mean = sum(targets) / count

    # Factor the regularized kernel matrix as L L^T. The diagonal penalty
    # smooths measurement noise and handles repeated feature profiles.
    lower = []
    for i, profile in enumerate(profiles):
        row = []
        for j, previous_row in enumerate(lower):
            covariance = _kernel(profile, profiles[j])
            subtotal = sum(a * b for a, b in zip(row, previous_row))
            row.append((covariance - subtotal) / previous_row[j])
        diagonal = _kernel(profile, profile) + 0.32
        row.append(sqrt(diagonal - sum(value * value for value in row)))
        lower.append(row)

    residuals = []
    for i, row in enumerate(lower):
        subtotal = sum(a * b for a, b in zip(row, residuals))
        residuals.append((targets[i] - mean - subtotal) / row[i])

    coefficients = [0.0] * count
    for i in range(count - 1, -1, -1):
        subtotal = sum(
            lower[j][i] * coefficients[j] for j in range(i + 1, count)
        )
        coefficients[i] = (residuals[i] - subtotal) / lower[i][i]

    predictions = []
    for car in test:
        profile = _profile(car)
        mpg = mean + sum(
            coefficient * _kernel(profile, known)
            for known, coefficient in zip(profiles, coefficients)
        )
        predictions.append(float(mpg))
    return predictions
