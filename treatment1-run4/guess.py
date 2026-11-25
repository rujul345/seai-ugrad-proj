from math import log, sqrt


def guess(train, test):
    """Return one predicted MPG per test car, in test order.

    A prediction of at least 30.0 meets the minimum MPG requirement.
    """
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [30.0 for _ in test]}

    def features(car):
        cylinders = car["Clndrs"]
        displacement = log(max(1.0, car["Volume"]) / 150.0)
        year = (car["Model"] - 76.0) / 6.0
        european = float(car["origin"] == 2)
        japanese = float(car["origin"] == 3)

        return [
            float(cylinders),
            float(cylinders == 4),
            float(cylinders == 6),
            float(cylinders == 8),
            displacement,
            displacement ** 2,
            max(0.0, displacement),
            max(0.0, displacement - log(2.0)),
            year,
            max(0.0, year),
            displacement * year,
            (cylinders - 4.0) * year,
            european,
            japanese,
            european * displacement,
            japanese * displacement,
            european * year,
            japanese * year,
        ]

    rows = [features(car) for car in train]
    targets = [float(car["Mpg+"]) for car in train]
    count = len(rows)
    mean_mpg = sum(targets) / count
    low_mpg = min(targets)
    high_mpg = max(targets)

    # Standardize the basis so the ridge penalty works across feature scales.
    columns = []
    for index, values in enumerate(zip(*rows)):
        mean = sum(values) / count
        scale = sqrt(sum((value - mean) ** 2 for value in values) / count)
        if scale > 0.0:
            columns.append((index, mean, max(scale, 0.1)))

    def standardized(row):
        return [(row[index] - mean) / scale for index, mean, scale in columns]

    design = [standardized(row) for row in rows]
    width = len(columns)
    matrix = [[0.0] * width for _ in range(width)]
    rhs = [0.0] * width
    for row, target in zip(design, targets):
        for i, value in enumerate(row):
            rhs[i] += value * (target - mean_mpg)
            for j in range(i + 1):
                matrix[i][j] += value * row[j]

    # Factor the regularized normal equations as L times its transpose.
    lower = [[0.0] * width for _ in range(width)]
    penalty = max(2.0, 0.015 * count)
    for i in range(width):
        matrix[i][i] += penalty
        for j in range(i + 1):
            remainder = matrix[i][j] - sum(
                lower[i][k] * lower[j][k] for k in range(j)
            )
            lower[i][j] = sqrt(remainder) if i == j else remainder / lower[j][j]

    intermediate = [0.0] * width
    for i in range(width):
        intermediate[i] = (
            rhs[i] - sum(lower[i][j] * intermediate[j] for j in range(i))
        ) / lower[i][i]

    weights = [0.0] * width
    for i in range(width - 1, -1, -1):
        weights[i] = (
            intermediate[i]
            - sum(lower[j][i] * weights[j] for j in range(i + 1, width))
        ) / lower[i][i]

    predictions = []
    for car in test:
        row = standardized(features(car))
        mpg = mean_mpg + sum(value * weight for value, weight in zip(row, weights))
        predictions.append(float(min(high_mpg, max(low_mpg, mpg))))

    return {"mpg": predictions}
