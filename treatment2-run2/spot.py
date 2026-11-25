from math import isfinite, log
from statistics import median

from guess import guess


def spot(train, test):
    """Score unusual measurements and fuel economy claims in test order."""
    if not test:
        return {"scores": [], "flags": []}

    columns = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    cylinders, volume, year, weight, acceleration, mpg = columns
    scales = (2.0, 0.25, 2.5, 500.0, 2.5)
    minimum_errors = (1.0, 15.0, 1.0, 250.0, 1.5, 5.0)

    def valid_number(value):
        return value is not None and isfinite(value) and value > 0

    def profile(car):
        values = [car[column] for column in columns[:-1]]
        values = [value if valid_number(value) else None for value in values]
        if values[1] is not None:
            values[1] = log(values[1])
        return tuple(values)

    profiles = [profile(car) for car in train]
    origins = {car["origin"] for car in train}
    cylinder_counts = {car[cylinders] for car in train}
    years = {car[year] for car in train}
    bounds = [
        (min(car[column] for car in train), max(car[column] for car in train))
        for column in columns
    ] if train else []

    def residuals(car, candidates):
        observed = profile(car)
        distances = []
        for index in candidates:
            other = profiles[index]
            components = [
                ((value - baseline) / scale) ** 2 if value is not None else 0.0
                for value, baseline, scale in zip(observed, other, scales)
            ]
            origin_penalty = 0.5 * (car["origin"] != train[index]["origin"])
            distances.append((sum(components) + origin_penalty, components, index))

        errors = []
        for position, column in enumerate(columns):
            actual = car[column]
            if not valid_number(actual) or not distances:
                errors.append(0.0)
                continue

            if column == mpg:
                nearest = sorted(distances, key=lambda item: item[0])[:12]
                estimate = median(train[index][mpg] for _, _, index in nearest)
                if all(value is not None for value in observed[:3]):
                    reference = [train[index] for index in candidates]
                    feature_estimate = guess(reference, [car])["mpg"][0]
                    estimate = 0.5 * (estimate + feature_estimate)
            else:
                nearest = sorted(
                    distances, key=lambda item: item[0] - item[1][position]
                )[:12]
                estimate = median(train[index][column] for _, _, index in nearest)

            errors.append(abs(actual - estimate))
        return errors

    # Measure typical prediction errors with each training car held out.
    calibration = [
        residuals(car, [i for i in range(len(train)) if i != held_out])
        for held_out, car in enumerate(train)
    ]
    tolerances = list(minimum_errors)
    for position, errors in enumerate(zip(*calibration)):
        ordered = sorted(errors)
        typical = median(ordered)
        upper = ordered[int(0.90 * (len(ordered) - 1))]
        tolerances[position] = max(tolerances[position], 3 * typical, 1.35 * upper)

    scores = []
    flags = []
    for car in test:
        candidates = [
            index for index, other in enumerate(train)
            if other["car_id"] != car["car_id"]
        ]
        errors = residuals(car, candidates)
        score = max(error / limit for error, limit in zip(errors, tolerances))

        for column in columns:
            if not valid_number(car[column]):
                score = max(score, 3.0)

        if train:
            if (
                car["origin"] not in origins
                or car[cylinders] not in cylinder_counts
                or car[year] not in years
            ):
                score = max(score, 2.0)

            for column, (low, high), floor in zip(columns, bounds, minimum_errors):
                value = car[column]
                if valid_number(value):
                    gap = max(low - value, value - high, 0.0)
                    score = max(score, gap / max(floor, 0.1 * (high - low)))

        scores.append(float(score))
        flags.append(score > 1.0)

    return {"scores": scores, "flags": flags}
