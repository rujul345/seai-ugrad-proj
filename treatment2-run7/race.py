from math import exp, log

from guess import guess


def _features(car):
    displacement = log(car["Volume"] / 150.0)
    year = (car["Model"] - 76.0) / 6.0
    cylinders = car["Clndrs"]
    origin = car["origin"]
    return (
        1.0,
        displacement,
        year,
        displacement * displacement,
        year * year,
        displacement * year,
        float(cylinders == 3),
        float(cylinders == 5),
        float(cylinders == 6),
        float(cylinders == 8),
        float(origin == 2),
        float(origin == 3),
        year * float(origin == 2),
        year * float(origin == 3),
    )


def _fit(rows, targets):
    """Fit ridge regression with an unpenalized intercept."""
    size = len(rows[0])
    matrix = [
        [sum(row[i] * row[j] for row in rows) for j in range(size)]
        + [sum(row[i] * target for row, target in zip(rows, targets))]
        for i in range(size)
    ]
    for i in range(1, size):
        matrix[i][i] += 1.0

    for i in range(size):
        pivot = max(range(i, size), key=lambda j: abs(matrix[j][i]))
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        for j in range(i + 1, size):
            factor = matrix[j][i] / matrix[i][i]
            for k in range(i + 1, size + 1):
                matrix[j][k] -= factor * matrix[i][k]

    coefficients = [0.0] * size
    for i in range(size - 1, -1, -1):
        remainder = sum(
            matrix[i][j] * coefficients[j] for j in range(i + 1, size)
        )
        coefficients[i] = (matrix[i][-1] - remainder) / matrix[i][i]
    return coefficients


def _predict(train, test):
    if len(train) < 20 or not test:
        return guess(train, test)["mpg"]

    rows = [_features(car) for car in train]
    targets = [log(car["Mpg+"]) for car in train]
    coefficients = _fit(rows, targets)

    def fitted(row):
        return sum(value * weight for value, weight in zip(row, coefficients))

    # Smooth remaining local variation with the existing neighbor predictor.
    residual_train = [
        dict(car, **{"Mpg+": target - fitted(row)})
        for car, row, target in zip(train, rows, targets)
    ]
    residuals = guess(residual_train, test)["mpg"]
    return [
        exp(fitted(_features(car)) + 0.5 * residual)
        for car, residual in zip(test, residuals)
    ]


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    model_predictions = _predict(train, test)
    baseline_predictions = [float(value) for value in baseline(train, test)]
    return {
        "model_predictions": model_predictions,
        "baseline_predictions": baseline_predictions,
    }
