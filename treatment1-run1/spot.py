from math import isfinite, sqrt
from statistics import median


_NUMERIC = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
_DISCRETE = ("Clndrs", "Model")


def _quantile(ordered, fraction):
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (position - lower) * (
        ordered[upper] - ordered[lower]
    )


def _number(value):
    return isinstance(value, (int, float)) and isfinite(value)


def _conditional_error(car, target, reference, scales, neighbors, skip=None):
    value = car.get(target)
    if not _number(value):
        return None

    predictors = [
        (column, car[column], scale)
        for column, scale in scales.items()
        if column != target and _number(car.get(column))
    ]
    origin = car.get("origin")
    distances = []
    for index, other in enumerate(reference):
        if index == skip:
            continue
        distance = sum(
            min(abs(observed - other[column]) / scale, 4.0)
            for column, observed, scale in predictors
        )
        if origin is not None and origin != other["origin"]:
            distance += 0.75
        distances.append((distance, other[target]))

    if not distances:
        return None

    distances.sort(key=lambda pair: pair[0])
    cutoff = distances[min(neighbors, len(distances)) - 1][0]
    local = sorted(outcome for distance, outcome in distances if distance <= cutoff)
    center = median(local)
    spread = _quantile(local, 0.75) - _quantile(local, 0.25)
    floor = 0.05 * scales[target]
    return abs(value - center) / (floor + 0.5 * spread)


def spot(train, test):
    """Return anomaly scores and flags in the order of the test cars."""
    if not test:
        return {"scores": [], "flags": []}
    if not train:
        return {"scores": [0.0] * len(test), "flags": [False] * len(test)}

    columns = {
        column: sorted(car[column] for car in train)
        for column in _NUMERIC
    }
    scales = {}
    bounds = {}
    for column, values in columns.items():
        middle = median(values)
        lower = _quantile(values, 0.25)
        upper = _quantile(values, 0.75)
        scales[column] = max(upper - lower, 0.01 * abs(middle), 1e-9)
        bounds[column] = (values[0], values[-1])

    levels = {column: set(columns[column]) for column in _DISCRETE}
    origins = {car["origin"] for car in train}
    neighbors = max(7, round(0.65 * sqrt(len(train))))
    calibration = {}
    if len(train) >= 8:
        for target in _NUMERIC:
            errors = [
                _conditional_error(car, target, train, scales, neighbors, index)
                for index, car in enumerate(train)
            ]
            calibration[target] = errors

    cutoffs = {
        target: max(2.5, _quantile(sorted(errors), 0.97))
        for target, errors in calibration.items()
    }
    training_scores = [
        max(errors[index] / cutoffs[target] for target, errors in calibration.items())
        for index in range(len(train))
    ] if calibration else []
    threshold = (
        max(1.0, _quantile(sorted(training_scores), 0.98))
        if training_scores else 1.0
    )

    scores = []
    for car in test:
        score = 1.5 if car.get("origin") not in origins else 0.0
        for column in _NUMERIC:
            value = car.get(column)
            if not _number(value):
                score = max(score, 1.5)
                continue

            low, high = bounds[column]
            outside = max(low - value, value - high, 0.0)
            if outside:
                score = max(score, 0.5 + 4.0 * outside / scales[column])

            if column in levels and value not in levels[column]:
                if value != int(value) or outside:
                    score = max(score, 1.5)

            if column in cutoffs:
                error = _conditional_error(car, column, train, scales, neighbors)
                score = max(score, error / cutoffs[column] / threshold)

        scores.append(float(score))

    return {"scores": scores, "flags": [score > 1.0 for score in scores]}