from math import exp, log, sqrt


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    if train and test:
        rows = [_features(car) for car in train]
        targets = [float(car["Mpg+"]) for car in train]
        mean = sum(targets) / len(targets)
        weights = _fit(rows, [target - mean for target in targets])
        predictions = []
        for car in test:
            query = _features(car)
            predictions.append(
                mean + sum(weight * _similarity(query, row)
                           for row, weight in zip(rows, weights))
            )
    else:
        predictions = [0.0 for _ in test]

    return {
        "model_predictions": predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }


def _features(car):
    return car["Clndrs"], log(car["Volume"]), car["Model"], car["origin"]


def _similarity(first, second):
    cylinders = (first[0] - second[0]) / 2.0
    volume = (first[1] - second[1]) / 0.35
    year = (first[2] - second[2]) / 4.0
    same_origin = first[3] == second[3]
    engine_distance = 0.5 * (cylinders ** 2 + volume ** 2)
    year_distance = 0.5 * year ** 2

    # Pool the broad engine and year trends across origins while allowing
    # closer matches to capture interactions and regional differences.
    broad = exp(-0.25 * engine_distance)
    trend = exp(-0.25 * year_distance)
    local = exp(-engine_distance - year_distance)
    return (
        0.65 * broad
        + 0.25 * trend
        + (0.35 + 0.25 * same_origin) * broad * trend
        + (0.18 + 0.12 * same_origin) * local
    )


def _fit(rows, targets):
    """Solve the regularized kernel system by Cholesky factorization."""
    lower = []
    forward = []
    for i, row in enumerate(rows):
        current = []
        for j, previous in enumerate(lower):
            covariance = _similarity(row, rows[j])
            overlap = sum(a * b for a, b in zip(current, previous))
            current.append((covariance - overlap) / previous[j])

        diagonal = sqrt(
            _similarity(row, row) + 0.12 - sum(value * value for value in current)
        )
        fitted = sum(a * b for a, b in zip(current, forward))
        forward.append((targets[i] - fitted) / diagonal)
        current.append(diagonal)
        lower.append(current)

    weights = [0.0] * len(rows)
    for i in range(len(rows) - 1, -1, -1):
        fitted = sum(lower[j][i] * weights[j] for j in range(i + 1, len(rows)))
        weights[i] = (forward[i] - fitted) / lower[i][i]
    return weights
