from math import exp, log, sqrt

import ezr


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    if not train or not test:
        model_predictions = [0.0 for _ in test]
    else:
        model_predictions = _predict_mpg(train, test)

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(mpg) for mpg in baseline(train, test)],
    }


def _predict_mpg(train, test):
    targets = [float(car["Mpg+"]) for car in train]
    average = ezr.mid(ezr.adds(targets))

    def features(car):
        return (
            log(car["Volume"] / 150.0),
            (car["Model"] - 76.0) / 4.0,
            (car["Clndrs"] - 6.0) / 2.0,
            car["origin"],
        )

    rows = [features(car) for car in train]
    # Factor the regularized kernel matrix, storing its lower triangle.
    lower = []
    for i, row in enumerate(rows):
        factor_row = []
        for j, previous in enumerate(rows[:i]):
            overlap = sum(a * b for a, b in zip(factor_row, lower[j]))
            factor_row.append((_kernel(row, previous) - overlap) / lower[j][j])
        diagonal = _kernel(row, row) + 0.22
        factor_row.append(sqrt(diagonal - sum(value * value for value in factor_row)))
        lower.append(factor_row)

    residuals = []
    for row, target in zip(lower, targets):
        overlap = sum(a * b for a, b in zip(row, residuals))
        residuals.append((target - average - overlap) / row[-1])

    coefficients = [0.0] * len(rows)
    for i in reversed(range(len(rows))):
        overlap = sum(
            lower[j][i] * coefficients[j] for j in range(i + 1, len(rows))
        )
        coefficients[i] = (residuals[i] - overlap) / lower[i][i]

    minimum, maximum = min(targets), max(targets)
    predictions = []
    for car in test:
        row = features(car)
        estimate = average + sum(
            coefficient * _kernel(row, known)
            for coefficient, known in zip(coefficients, rows)
        )
        predictions.append(float(min(maximum, max(minimum, estimate))))
    return predictions


def _kernel(left, right):
    volume, year, cylinders, origin = left
    other_volume, other_year, other_cylinders, other_origin = right
    same_origin = origin == other_origin

    # Share the broad displacement and year trends across origins.
    trend = 1.0 + 1.4 * volume * other_volume + 0.4 * year * other_year
    trend += 0.15 * same_origin

    # Let nearby cars refine the trend, with extra weight for the same origin.
    distance = (
        ((volume - other_volume) / 0.35) ** 2
        + ((year - other_year) / 1.25) ** 2
        + ((cylinders - other_cylinders) / 1.5) ** 2
    )
    return trend + (0.55 + 0.25 * same_origin) * exp(-0.5 * distance)
