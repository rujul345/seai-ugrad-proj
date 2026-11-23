def guess(train, test):
    """Return one predicted MPG per test car, in the same order as test."""
    from math import exp, log

    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [30.0 for _ in test]}

    def features(car):
        return (
            log(car["Volume"]) / 0.4,
            car["Model"] / 4.0,
            car["Clndrs"] / 2.0,
            car["origin"],
        )

    def solve(matrix, rhs):
        # The weighted normal equations are positive definite after regularization.
        size = len(rhs)
        for i in range(size):
            pivot = matrix[i][i]
            for j in range(i + 1, size):
                factor = matrix[j][i] / pivot
                for k in range(i + 1, size):
                    matrix[j][k] -= factor * matrix[i][k]
                rhs[j] -= factor * rhs[i]

        coefficients = [0.0] * size
        for i in range(size - 1, -1, -1):
            remaining = sum(
                matrix[i][j] * coefficients[j] for j in range(i + 1, size)
            )
            coefficients[i] = (rhs[i] - remaining) / matrix[i][i]
        return coefficients

    observations = [(features(car), float(car["Mpg+"])) for car in train]
    minimum = min(mpg for _, mpg in observations)
    maximum = max(mpg for _, mpg in observations)
    predictions = []

    for car in test:
        volume, year, cylinders, origin = features(car)
        neighbors = []
        for (other_volume, other_year, other_cylinders, other_origin), mpg in observations:
            dv = other_volume - volume
            dy = other_year - year
            dc = other_cylinders - cylinders
            distance = dv * dv + dy * dy + 0.6 * dc * dc
            distance += 0.9 * (other_origin != origin)
            row = (1.0, dv, dy, dc, float(other_origin == 2) - (origin == 2),
                   float(other_origin == 3) - (origin == 3))
            neighbors.append((distance, row, mpg))

        distances = sorted(distance for distance, _, _ in neighbors)
        nearest = distances[0]
        bandwidth = max(0.5, distances[min(19, len(distances) - 1)] - nearest)
        penalty = (0.0, 0.8, 0.8, 2.0, 2.0, 2.0)
        size = len(penalty)
        matrix = [[0.0] * size for _ in range(size)]
        rhs = [0.0] * size
        for i, regularization in enumerate(penalty):
            matrix[i][i] = regularization

        for distance, row, mpg in neighbors:
            weight = exp(-0.5 * (distance - nearest) / bandwidth)
            for i, value in enumerate(row):
                weighted_value = weight * value
                rhs[i] += weighted_value * mpg
                for j, other_value in enumerate(row):
                    matrix[i][j] += weighted_value * other_value

        estimate = solve(matrix, rhs)[0]
        predictions.append(float(min(maximum, max(minimum, estimate))))

    return {"mpg": predictions}