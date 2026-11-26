from math import exp, log

import ezr


_FEATURES = ("Clndrs", "Volume", "Model", "origin")


def _coordinates(car):
    cylinders, volume, year, origin = (car[name] for name in _FEATURES)
    return (
        cylinders,
        log(volume) if volume is not None and volume > 0 else None,
        year,
        origin,
    )


def _intercept(matrix, target):
    """Solve the regularized normal equations and return the intercept."""
    size = len(target)
    for pivot in range(size - 1, 0, -1):
        for row in range(pivot):
            factor = matrix[row][pivot] / matrix[pivot][pivot]
            target[row] -= factor * target[pivot]
            for column in range(row, pivot):
                matrix[row][column] -= factor * matrix[column][pivot]
    return target[0] / matrix[0][0]


def _predict(rows, query, origin_column):
    active = [at for at in range(3) if query[at] is not None]
    scales = (2.0, 0.30, 3.0)
    size = 1 + len(active)
    matrix = [[0.0] * size for _ in range(size)]
    target = [0.0] * size
    total_weight = 0.0

    for row, mpg in rows:
        offsets = [(row[at] - query[at]) / scales[at] for at in active]
        numeric_distance = sum(offset * offset for offset in offsets)
        origin_distance = (
            ezr.gap(origin_column, row[3], query[3])
            if query[3] is not None else 0.0
        )
        distance = numeric_distance + 1.2 * origin_distance
        weight = exp(-0.5 * distance) + 0.01 / (1.0 + distance)
        total_weight += weight
        terms = [1.0, *offsets]

        for i, term in enumerate(terms):
            weighted_term = weight * term
            target[i] += weighted_term * mpg
            for j in range(i, size):
                matrix[i][j] += weighted_term * terms[j]

    for at in range(1, size):
        matrix[at][at] += 0.08 * total_weight

    return _intercept(matrix, target)


def race(train, test, baseline):
    """Return the model's and the supplied baseline's MPG predictions."""
    if train and test:
        origin_column = ezr.Sym("origin")
        rows = [(_coordinates(car), float(car["Mpg+"])) for car in train]
        low = min(mpg for _, mpg in rows)
        high = max(mpg for _, mpg in rows)
        model_predictions = [
            max(low, min(high, _predict(rows, _coordinates(car), origin_column)))
            for car in test
        ]
    else:
        model_predictions = [0.0 for _ in test]

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
