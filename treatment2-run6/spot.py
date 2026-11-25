from math import isfinite
from statistics import median

from guess import guess


def spot(train, test):
    """Score unusual measurements and suspicious MPG claims in test order."""
    if not test:
        return {"scores": [], "flags": []}

    columns = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
    origin = 3
    mpg = 6

    def measurements(car):
        values = tuple(car[column] for column in columns)
        return tuple(
            value if value is not None and isfinite(value) else None
            for value in values
        )

    def invalid(values):
        return any(value is None or value <= 0 for value in values)

    queries = [measurements(car) for car in test]
    if not train:
        scores = [2.0 if invalid(row) else 0.0 for row in queries]
        return {"scores": scores, "flags": [score >= 1.0 for score in scores]}

    reference = [measurements(car) for car in train]
    observed = list(zip(*reference))
    bounds = [(min(values), max(values)) for values in observed]
    minimum_scales = (1.0, 20.0, 2.0, 1.0, 200.0, 1.5, 3.0)

    def quantile(values, fraction):
        ordered = sorted(values)
        position = fraction * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (position - lower) * (
            ordered[upper] - ordered[lower]
        )

    scales = [
        max(floor, quantile(values, 0.75) - quantile(values, 0.25))
        for values, floor in zip(observed, minimum_scales)
    ]
    origins = set(observed[origin])

    # Estimate each measurement from nearby cars using the other measurements.
    # Exclude MPG from every predictor so a false claim cannot mask itself.
    def local_residuals(row, omit=None):
        neighbors = [[] for _ in columns]
        for index, other in enumerate(reference):
            if index == omit:
                continue
            distances = [
                0.0 if value is None else
                float(value != other[column]) if column == origin else
                abs(value - other[column]) / scales[column]
                for column, value in enumerate(row[:mpg])
            ]
            total = sum(distances)
            for column in range(len(columns)):
                if column == origin or row[column] is None:
                    continue
                distance = total - distances[column] if column < mpg else total
                neighbors[column].append((distance, index))

        residuals = [0.0] * len(columns)
        for column, candidates in enumerate(neighbors):
            if candidates:
                nearest = sorted(candidates)[:9]
                expected = median(reference[index][column] for _, index in nearest)
                residuals[column] = abs(row[column] - expected)
        return residuals

    calibration = [
        local_residuals(row, omit=index) for index, row in enumerate(reference)
    ]
    # Use leave-one-out errors to set a separate cutoff for each measurement.
    # The floors keep tightly clustered measurements from producing tiny cutoffs.
    residual_floors = (2.0, 35.0, 4.0, 1.0, 350.0, 2.5, 6.0)
    cutoffs = [
        max(floor, quantile(errors, 0.98) * 1.1)
        for floor, errors in zip(residual_floors, zip(*calibration))
    ]

    # The existing MPG model gives an independent estimate based on the inputs.
    # Only pass rows whose model inputs are available.
    eligible = [
        index for index, row in enumerate(queries)
        if row[mpg] is not None and all(value is not None for value in row[:4])
    ]
    predictions = guess(train, [test[index] for index in eligible])["mpg"]
    expected_mpg = dict(zip(eligible, predictions))
    mpg_cutoff = max(8.0, cutoffs[mpg])

    scores = []
    for index, row in enumerate(queries):
        score = 2.0 if invalid(row) or row[origin] not in origins else 0.0

        if len(train) > 1:
            score = max(
                score,
                max(
                    error / cutoff
                    for error, cutoff in zip(local_residuals(row), cutoffs)
                ),
            )

        # Values beyond the training range matter in proportion to how far
        # they exceed it. Allow ordinary variation near the observed endpoints.
        for column, value in enumerate(row):
            if value is None or column == origin:
                continue
            low, high = bounds[column]
            excess = max(low - value, value - high, 0.0)
            score = max(score, excess / max(minimum_scales[column], 0.15 * (high - low)))

        if index in expected_mpg:
            score = max(score, abs(row[mpg] - expected_mpg[index]) / mpg_cutoff)

        scores.append(float(score))

    return {"scores": scores, "flags": [score >= 1.0 for score in scores]}
