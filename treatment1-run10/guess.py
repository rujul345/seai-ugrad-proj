from math import exp, log


def guess(train, test):
    """train: cars, all columns known. test: cars, features only. Return
    {"mpg": [...]}: one predicted Mpg (a float) per test car, in the same
    order as test."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [30.0 for _ in test]}

    def features(car):
        return (
            log(car["Volume"]) / 0.35,
            car["Model"] / 4.0,
            car["Clndrs"] / 2.0,
            car["origin"],
        )

    examples = [(features(car), float(car["Mpg+"])) for car in train]
    lowest = min(mpg for _, mpg in examples)
    highest = max(mpg for _, mpg in examples)
    predictions = []

    for car in test:
        volume, year, cylinders, origin = features(car)
        neighbors = []
        for (v, y, c, o), mpg in examples:
            offsets = (v - volume, y - year, c - cylinders)
            distance = sum(value * value for value in offsets)
            if o != origin:
                distance += 0.75
            neighbors.append((distance, offsets, mpg))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        bandwidth_squared = max(0.15, neighbors[min(19, len(neighbors) - 1)][0])
        matrix = [[0.0] * 5 for _ in range(4)]
        for distance, offsets, mpg in neighbors:
            if distance > 12.0 * bandwidth_squared:
                break
            weight = exp(-1.25 * distance / bandwidth_squared)
            row = (1.0, *offsets)
            for i in range(4):
                factor = weight * row[i]
                for j in range(4):
                    matrix[i][j] += factor * row[j]
                matrix[i][4] += factor * mpg

        # Penalize slopes so sparse neighborhoods fall back toward a local mean.
        penalty = 0.05 * matrix[0][0]
        for i in range(1, 4):
            matrix[i][i] += penalty

        # The intercept is the estimate at the query, where offsets are zero.
        for i in range(4):
            pivot = matrix[i][i]
            for j in range(i, 5):
                matrix[i][j] /= pivot
            for k in range(4):
                if k != i:
                    factor = matrix[k][i]
                    for j in range(i, 5):
                        matrix[k][j] -= factor * matrix[i][j]

        predictions.append(float(min(highest, max(lowest, matrix[0][4]))))

    return {"mpg": predictions}
