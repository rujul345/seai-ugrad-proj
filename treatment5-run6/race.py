from math import exp, log, sqrt

import ezr


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    model_predictions = _predict_mpg(train, test)
    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(mpg) for mpg in baseline(train, test)],
    }


def _predict_mpg(train, test):
    if not test or not train:
        return [0.0] * len(test)

    targets = [float(car["Mpg+"]) for car in train]
    average = float(ezr.mid(ezr.adds(targets)))
    if len(train) == 1:
        return [average] * len(test)

    def features(car):
        volume = car.get("Volume")
        return (
            car.get("Clndrs"),
            log(volume) if volume is not None and volume > 0 else None,
            car.get("Model"),
            car.get("origin"),
        )

    rows = [features(car) for car in train]
    numeric = [
        ezr.adds(value for value in column if value is not None)
        for column in list(zip(*rows))[:3]
    ]

    def standardize(row):
        return tuple(
            (value - col.mu) / (col.sd or 1.0) if value is not None else None
            for value, col in zip(row, numeric)
        ) + (row[3],)

    def kernel(left, right):
        distance = 0.0
        trend = 0.0
        for a, b, weight in zip(left[:3], right[:3], (0.18, 0.85, 0.40)):
            if a is not None and b is not None:
                distance += weight * (a - b) ** 2
                trend += weight * a * b

        origin_match = left[3] is not None and left[3] == right[3]
        return (
            1.0
            + 0.30 * trend
            + 0.12 * origin_match
            + (0.82 + 0.18 * origin_match) * exp(-0.5 * distance)
        )

    vectors = [standardize(row) for row in rows]
    size = len(vectors)

    # Factor the regularized kernel matrix and solve for the row coefficients.
    lower = []
    forward = []
    for i, vector in enumerate(vectors):
        row = []
        for j, previous in enumerate(lower):
            product = sum(a * b for a, b in zip(row, previous))
            row.append((kernel(vector, vectors[j]) - product) / previous[j])

        diagonal = sqrt(kernel(vector, vector) + 0.18 - sum(x * x for x in row))
        residual = targets[i] - average - sum(
            value * solved for value, solved in zip(row, forward)
        )
        forward.append(residual / diagonal)
        row.append(diagonal)
        lower.append(row)

    coefficients = [0.0] * size
    for i in range(size - 1, -1, -1):
        residual = forward[i] - sum(
            lower[j][i] * coefficients[j] for j in range(i + 1, size)
        )
        coefficients[i] = residual / lower[i][i]

    minimum, maximum = min(targets), max(targets)
    predictions = []
    for car in test:
        vector = standardize(features(car))
        if all(value is None for value in vector):
            predictions.append(average)
            continue
        prediction = average + sum(
            coefficient * kernel(vector, peer)
            for coefficient, peer in zip(coefficients, vectors)
        )
        predictions.append(float(max(minimum, min(maximum, prediction))))

    return predictions
