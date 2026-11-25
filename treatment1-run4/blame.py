from math import factorial, log, sqrt


def blame(train, car, direction):
    """Rank the car's features by their contribution in the requested direction."""
    if not train:
        return {"features": []}

    names = ("Clndrs", "Volume", "Model", "origin")

    def basis(values):
        cylinders, volume, model, origin = values
        displacement = log(max(1.0, volume) / 150.0)
        year = (model - 76.0) / 6.0
        european = float(origin == 2)
        japanese = float(origin == 3)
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

    background = [tuple(row[name] for name in names) for row in train]
    current = tuple(car[name] for name in names)
    rows = [basis(values) for values in background]
    targets = [row["Mpg+"] for row in train]
    count = len(rows)
    mean_mpg = sum(targets) / count

    # Use the same standardized ridge model as the MPG predictor.
    columns = []
    for index, values in enumerate(zip(*rows)):
        mean = sum(values) / count
        scale = sqrt(sum((value - mean) ** 2 for value in values) / count)
        if scale > 0.0:
            columns.append((index, mean, max(scale, 0.1)))

    if not columns:
        return {"features": []}

    width = len(columns)
    matrix = [[0.0] * width for _ in range(width)]
    rhs = [0.0] * width
    for raw_row, target in zip(rows, targets):
        row = [(raw_row[index] - mean) / scale for index, mean, scale in columns]
        centered_target = target - mean_mpg
        for i, value in enumerate(row):
            rhs[i] += value * centered_target
            for j in range(i + 1):
                matrix[i][j] += value * row[j]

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

    # Replacing features as groups keeps each feature's derived terms together.
    # Average over training cars and all feature orderings to share interactions.
    feature_count = len(names)
    bits = [1 << i for i in range(feature_count)]
    subset_count = 1 << feature_count
    coefficients = [(index, weight / scale)
                    for (index, _, scale), weight in zip(columns, weights)]
    subset_scores = []
    subset_sizes = []

    for subset in range(subset_count):
        included = [bool(subset & bit) for bit in bits]
        subset_sizes.append(sum(included))
        total = 0.0
        for reference in background:
            values = tuple(
                current[i] if present else reference[i]
                for i, present in enumerate(included)
            )
            row = basis(values)
            total += sum(row[index] * coefficient for index, coefficient in coefficients)
        subset_scores.append(total / count)

    order_weights = [
        factorial(size) * factorial(feature_count - size - 1)
        / factorial(feature_count)
        for size in range(feature_count)
    ]
    sign = -1 if direction == "poor" else 1
    ranked = []
    for name, bit in zip(names, bits):
        contribution = sum(
            order_weights[subset_sizes[subset]]
            * (subset_scores[subset | bit] - subset_scores[subset])
            for subset in range(subset_count)
            if not subset & bit
        )
        score = sign * contribution
        if score > 1e-9:
            ranked.append((score, name))

    ranked.sort(key=lambda item: -item[0])
    return {"features": [name for _, name in ranked]}
