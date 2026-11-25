from math import exp, log, sqrt


def race(train, test, baseline):
    """Predict MPG and collect the supplied baseline's predictions in test order."""
    model_predictions = _predict_mpg(train, test)
    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(mpg) for mpg in baseline(train, test)],
    }


def _features(car):
    return (
        (car["Clndrs"] - 5.0) / 2.0,
        log(car["Volume"] / 150.0) / 0.35,
        (car["Model"] - 76.0) / 4.0,
        car["origin"],
    )


def _similarity(left, right):
    cylinders, volume, year, origin = left
    other_cylinders, other_volume, other_year, other_origin = right
    same_origin = origin == other_origin

    # Combine a broad displacement and model-year trend with local corrections.
    trend = 1.0 + volume * other_volume + year * other_year
    distance = (
        (cylinders - other_cylinders) ** 2
        + (volume - other_volume) ** 2
        + (year - other_year) ** 2
    )
    local = exp(-0.5 * distance) * (0.65 + 0.35 * same_origin)
    return trend + 0.2 * same_origin + local


def _predict_mpg(train, test):
    if not test:
        return []
    if not train:
        return [0.0 for _ in test]

    inputs = [_features(car) for car in train]
    targets = [float(car["Mpg+"]) for car in train]
    mean = sum(targets) / len(targets)
    low, high = min(targets), max(targets)
    size = len(inputs)

    # Factor the regularized kernel matrix as lower times lower transpose.
    lower = []
    forward = []
    for i, current in enumerate(inputs):
        row = []
        for j, previous in enumerate(lower):
            value = _similarity(current, inputs[j])
            value -= sum(a * b for a, b in zip(row, previous))
            row.append(value / previous[j])

        diagonal = _similarity(current, current) + 0.25
        diagonal -= sum(value * value for value in row)
        row.append(sqrt(diagonal))
        lower.append(row)

        residual = targets[i] - mean
        residual -= sum(a * b for a, b in zip(row, forward))
        forward.append(residual / row[i])

    weights = [0.0] * size
    for i in range(size - 1, -1, -1):
        residual = forward[i] - sum(
            lower[j][i] * weights[j] for j in range(i + 1, size)
        )
        weights[i] = residual / lower[i][i]

    predictions = []
    for car in test:
        current = _features(car)
        prediction = mean + sum(
            weight * _similarity(current, known)
            for weight, known in zip(weights, inputs)
        )
        predictions.append(min(high, max(low, prediction)))
    return predictions
