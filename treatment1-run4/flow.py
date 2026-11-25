from math import log, sqrt


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car meets the minimum predicted MPG."""
    if not train:
        decision = "reject" if 30.0 < threshold else "accept"
        return {"decisions": [decision for _ in incoming]}

    targets = [car["Mpg+"] for car in train]
    low_mpg, high_mpg = min(targets), max(targets)
    if high_mpg < threshold or low_mpg >= threshold:
        decision = "reject" if high_mpg < threshold else "accept"
        return {"decisions": [decision for _ in incoming]}

    def features(car):
        cylinders = car["Clndrs"]
        displacement = log(max(1.0, car["Volume"]) / 150.0)
        year = (car["Model"] - 76.0) / 6.0
        european = float(car["origin"] == 2)
        japanese = float(car["origin"] == 3)
        return (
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
        )

    rows = [features(car) for car in train]
    count = len(rows)
    mean_mpg = sum(targets) / count
    columns = []
    for index, values in enumerate(zip(*rows)):
        mean = sum(values) / count
        scale = sqrt(sum((value - mean) ** 2 for value in values) / count)
        if scale > 0.0:
            columns.append((index, mean, max(scale, 0.1)))

    def standardize(row):
        return [(row[index] - mean) / scale for index, mean, scale in columns]

    # Fit ridge regression once, before consuming the incoming iterator.
    width = len(columns)
    matrix = [[0.0] * width for _ in range(width)]
    rhs = [0.0] * width
    for raw_row, target in zip(rows, targets):
        row = standardize(raw_row)
        for i, value in enumerate(row):
            rhs[i] += value * (target - mean_mpg)
            for j in range(i + 1):
                matrix[i][j] += value * row[j]

    penalty = max(2.0, 0.015 * count)
    lower = [[0.0] * width for _ in range(width)]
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

    decisions = []
    for car in incoming:
        row = standardize(features(car))
        mpg = mean_mpg + sum(value * weight for value, weight in zip(row, weights))
        decisions.append("reject" if mpg < threshold else "accept")

    return {"decisions": decisions}
