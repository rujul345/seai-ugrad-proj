from math import exp, sqrt

import ezr


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    model_predictions = _predict_mpg(train, test)
    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(mpg) for mpg in baseline(train, test)],
    }


def _predict_mpg(train, test):
    if not test:
        return []
    if not train:
        return [0.0] * len(test)

    numeric_features = ("Clndrs", "Volume", "Model")
    minimum_scales = (1.0, 40.0, 2.0)
    columns = [
        ezr.adds(car[name] for car in train if car[name] is not None)
        for name in numeric_features
    ]
    centers = [ezr.mid(column) for column in columns]
    scales = [
        max(minimum, ezr.div(column))
        for column, minimum in zip(columns, minimum_scales)
    ]

    def features(car):
        values = (car[name] for name in numeric_features)
        numeric = tuple(
            0.0 if value is None else (value - center) / scale
            for value, center, scale in zip(values, centers, scales)
        )
        return (*numeric, car["origin"])

    rows = [features(car) for car in train]
    targets = [car["Mpg+"] for car in train]
    mean_mpg = ezr.mid(ezr.adds(targets))
    coefficients = _fit_kernel(rows, [mpg - mean_mpg for mpg in targets])

    lower, upper = min(targets), max(targets)
    predictions = []
    for car in test:
        query = features(car)
        mpg = mean_mpg + sum(
            coefficient * _kernel(query, row)
            for coefficient, row in zip(coefficients, rows)
        )
        predictions.append(float(max(lower, min(upper, mpg))))
    return predictions


def _kernel(left, right):
    cylinders, volume, year = (
        (left[index] - right[index]) ** 2 for index in range(3)
    )
    origin = left[3] != right[3]

    # A broad kernel captures the MPG trend across engines and model years.
    # A narrower kernel lets nearby cars adjust that trend.
    broad = exp(-0.10 * cylinders - 0.30 * volume - 0.22 * year - 0.15 * origin)
    local = exp(-0.40 * cylinders - 2.00 * volume - 0.90 * year - 0.55 * origin)
    return broad + 0.35 * local


def _fit_kernel(rows, residuals):
    """Solve the regularized kernel system by Cholesky factorization."""
    factor = []
    for i, row in enumerate(rows):
        current = []
        for j, previous in enumerate(factor):
            remainder = _kernel(row, rows[j]) - sum(
                a * b for a, b in zip(current, previous)
            )
            current.append(remainder / previous[j])

        # Regularization keeps duplicate feature vectors well conditioned.
        diagonal = _kernel(row, row) + 0.15 - sum(value ** 2 for value in current)
        current.append(sqrt(diagonal))
        factor.append(current)

    forward = []
    for row, residual in zip(factor, residuals):
        remainder = residual - sum(a * b for a, b in zip(row, forward))
        forward.append(remainder / row[-1])

    coefficients = [0.0] * len(rows)
    for i in range(len(rows) - 1, -1, -1):
        remainder = forward[i] - sum(
            factor[j][i] * coefficients[j] for j in range(i + 1, len(rows))
        )
        coefficients[i] = remainder / factor[i][i]

    return coefficients
