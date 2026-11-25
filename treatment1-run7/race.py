from math import exp, log, sqrt


def race(train, test, baseline):
    """Return MPG predictions from the fitted model and the supplied baseline."""
    if not test:
        predictions = []
    elif not train:
        predictions = [30.0] * len(test)
    else:
        predictions = _predict_mpg(train, test)

    return {
        "model_predictions": predictions,
        "baseline_predictions": [float(mpg) for mpg in baseline(train, test)],
    }


def _features(car):
    return (
        (car["Clndrs"] - 4.0) / 2.0,
        log(car["Volume"] / 150.0) / 0.32,
        (car["Model"] - 76.0) / 4.0,
        car["origin"],
    )


def _similarity(left, right):
    cylinders, volume, year, origin = left
    other_cylinders, other_volume, other_year, other_origin = right
    same_origin = origin == other_origin

    # A broad trend captures changes with engine size and model year.
    trend = (
        1.0
        + 0.12 * cylinders * other_cylinders
        + 0.4 * volume * other_volume
        + 0.3 * year * other_year
        + 0.15 * same_origin
    )

    # Smooth corrections let similar configurations share information.
    distance = (
        0.45 * (cylinders - other_cylinders) ** 2
        + (volume - other_volume) ** 2
        + (year - other_year) ** 2
    )
    local = (1.0 if same_origin else 0.75) * (
        0.75 * exp(-0.35 * distance) + 0.25 * exp(-1.25 * distance)
    )
    return trend + local


def _predict_mpg(train, test):
    points = [_features(car) for car in train]
    mpg = [car["Mpg+"] for car in train]
    mean_mpg = sum(mpg) / len(mpg)
    size = len(points)
    regularization = 0.35

    # Factor the regularized kernel matrix as L times its transpose.
    lower = []
    for i, point in enumerate(points):
        row = []
        for j, other_row in enumerate(lower):
            value = _similarity(point, points[j])
            value -= sum(a * b for a, b in zip(row, other_row))
            row.append(value / other_row[j])
        diagonal = _similarity(point, point) + regularization
        row.append(sqrt(diagonal - sum(value * value for value in row)))
        lower.append(row)

    # Solve the two triangular systems for the kernel weights.
    intermediate = []
    for i, row in enumerate(lower):
        value = mpg[i] - mean_mpg
        value -= sum(a * b for a, b in zip(row, intermediate))
        intermediate.append(value / row[i])

    weights = [0.0] * size
    for i in range(size - 1, -1, -1):
        value = intermediate[i]
        value -= sum(lower[j][i] * weights[j] for j in range(i + 1, size))
        weights[i] = value / lower[i][i]

    predictions = []
    for car in test:
        point = _features(car)
        predictions.append(
            mean_mpg
            + sum(
                weight * _similarity(point, other)
                for weight, other in zip(weights, points)
            )
        )
    return predictions
