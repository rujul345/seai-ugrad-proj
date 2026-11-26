from math import log, sqrt

from guess import guess


def _solve(matrix, rhs):
    """Solve the regularized normal equations by elimination."""
    size = len(rhs)
    for column in range(size):
        pivot = matrix[column][column]
        for row in range(column + 1, size):
            factor = matrix[row][column] / pivot
            for index in range(column + 1, size):
                matrix[row][index] -= factor * matrix[column][index]
            rhs[row] -= factor * rhs[column]

    weights = [0.0] * size
    for row in range(size - 1, -1, -1):
        fitted = sum(
            matrix[row][column] * weights[column]
            for column in range(row + 1, size)
        )
        weights[row] = (rhs[row] - fitted) / matrix[row][row]
    return weights


def _predict_mpg(train, test):
    if not test or len(train) < 12:
        return guess(train, test)["mpg"]

    numeric = ("Volume", "Model")
    count = len(train)
    centers = {}
    scales = {}
    for name in numeric:
        values = [
            log(max(1.0, car[name])) if name == "Volume" else car[name]
            for car in train
        ]
        center = sum(values) / count
        centers[name] = center
        scales[name] = sqrt(sum((value - center) ** 2 for value in values) / count) or 1.0

    cylinders = sorted({car["Clndrs"] for car in train})
    origins = sorted({car["origin"] for car in train})

    def features(car):
        volume = car.get("Volume")
        year = car.get("Model")
        volume = centers["Volume"] if volume is None else log(max(1.0, volume))
        year = centers["Model"] if year is None else year
        engine = (volume - centers["Volume"]) / scales["Volume"]
        model = (year - centers["Model"]) / scales["Model"]
        cylinder = car.get("Clndrs")
        origin = car.get("origin")
        return (
            [1.0, engine, model, engine * engine, model * model, engine * model]
            + [float(cylinder == value) for value in cylinders]
            + [float(origin == value) for value in origins]
        )

    rows = [features(car) for car in train]
    size = len(rows[0])
    matrix = [[0.0] * size for _ in range(size)]
    rhs = [0.0] * size
    for row, car in zip(rows, train):
        mpg = car["Mpg+"]
        for i, value in enumerate(row):
            rhs[i] += value * mpg
            for j in range(i, size):
                matrix[i][j] += value * row[j]

    for i in range(1, size):
        matrix[i][i] += 4.0
        for j in range(i):
            matrix[i][j] = matrix[j][i]
    weights = _solve(matrix, rhs)

    def trend(row):
        return sum(weight * value for weight, value in zip(weights, row))

    # Use nearby cars to correct the fitted trend for local MPG patterns.
    residual_train = [
        dict(car, **{"Mpg+": car["Mpg+"] - trend(row)})
        for car, row in zip(train, rows)
    ]
    residuals = guess(residual_train, test)["mpg"]
    low = min(car["Mpg+"] for car in train)
    high = max(car["Mpg+"] for car in train)
    return [
        min(high, max(low, trend(features(car)) + 0.75 * residual))
        for car, residual in zip(test, residuals)
    ]


def race(train, test, baseline):
    """Return MPG predictions from the model and the supplied baseline."""
    model_predictions = _predict_mpg(train, test)
    return {
        "model_predictions": [float(value) for value in model_predictions],
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
