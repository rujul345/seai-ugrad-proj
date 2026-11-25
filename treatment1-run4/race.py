from math import exp, log, sqrt
from statistics import median


def race(train, test, baseline):
    """Return MPG predictions from the yard model and the supplied baseline."""
    model_predictions = _predict_mpg(train, test)
    baseline_predictions = [float(value) for value in baseline(train, test)]
    return {
        "model_predictions": model_predictions,
        "baseline_predictions": baseline_predictions,
    }


def _predict_mpg(train, test):
    if not test:
        return []
    if not train:
        return [30.0] * len(test)

    names = ("Clndrs", "Volume", "Model", "origin")
    defaults = [median(car[name] for car in train) for name in names[:3]]
    defaults.append(max((1, 2, 3), key=lambda origin: sum(
        car["origin"] == origin for car in train
    )))

    def profile(car):
        cylinders, volume, model, origin = (
            car[name] if car[name] is not None else default
            for name, default in zip(names, defaults)
        )
        return cylinders, log(max(1.0, volume) / 150.0), (model - 76.0) / 6.0, origin

    def basis(profile):
        cylinders, volume, year, origin = profile
        european = float(origin == 2)
        japanese = float(origin == 3)
        return (
            cylinders,
            float(cylinders == 4),
            float(cylinders == 6),
            float(cylinders == 8),
            volume,
            volume ** 2,
            max(0.0, volume),
            max(0.0, volume - log(2.0)),
            year,
            max(0.0, year),
            volume * year,
            (cylinders - 4.0) * year,
            european,
            japanese,
            european * volume,
            japanese * volume,
            european * year,
            japanese * year,
        )

    profiles = [profile(car) for car in train]
    rows = [basis(row) for row in profiles]
    targets = [float(car["Mpg+"]) for car in train]
    count = len(targets)
    mean_mpg = sum(targets) / count
    low_mpg, high_mpg = min(targets), max(targets)

    columns = []
    for index, values in enumerate(zip(*rows)):
        mean = sum(values) / count
        scale = sqrt(sum((value - mean) ** 2 for value in values) / count)
        if scale > 0.0:
            columns.append((index, mean, max(scale, 0.1)))

    def standardize(row):
        return [(row[index] - mean) / scale for index, mean, scale in columns]

    design = [standardize(row) for row in rows]
    width = len(columns)
    matrix = [[0.0] * width for _ in range(width)]
    rhs = [0.0] * width
    for row, target in zip(design, targets):
        for i, value in enumerate(row):
            rhs[i] += value * (target - mean_mpg)
            for j in range(i + 1):
                matrix[i][j] += value * row[j]

    # Fit the global MPG trend with ridge regression.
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

    coefficients = [0.0] * width
    for i in range(width - 1, -1, -1):
        coefficients[i] = (
            intermediate[i]
            - sum(lower[j][i] * coefficients[j] for j in range(i + 1, width))
        ) / lower[i][i]

    def trend(row):
        return mean_mpg + sum(value * coef for value, coef in zip(row, coefficients))

    residuals = [target - trend(row) for row, target in zip(design, targets)]

    predictions = []
    for car in test:
        current = profile(car)
        cylinders, volume, year, origin = current
        weighted_residual = 0.0
        # Shrink the local correction when few comparable cars are available.
        total_weight = 4.0
        for reference, residual in zip(profiles, residuals):
            ref_cylinders, ref_volume, ref_year, ref_origin = reference
            distance = (
                ((volume - ref_volume) / 0.18) ** 2
                + ((year - ref_year) / 0.40) ** 2
                + ((cylinders - ref_cylinders) / 1.5) ** 2
                + 1.5 * (origin != ref_origin)
            )
            weight = exp(-0.5 * distance)
            weighted_residual += weight * residual
            total_weight += weight

        mpg = trend(standardize(basis(current))) + weighted_residual / total_weight
        predictions.append(float(min(high_mpg, max(low_mpg, mpg))))

    return predictions
