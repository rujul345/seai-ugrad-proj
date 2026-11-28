from math import ceil, isfinite

import ezr

from guess import guess


def spot(train, test):
    """Return one anomaly score and one suspiciousness flag per test car."""
    if not test:
        return {"scores": [], "flags": []}
    if not train:
        return {"scores": [0.0 for _ in test], "flags": [False for _ in test]}

    measurements = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    names = (*measurements, "origin")
    known = [tuple(car[name] for name in names) for car in train]
    table = ezr.Tbl([list(names), *known])
    scales = [
        max(ezr.div(table.cols[i]), 1.0) for i in range(len(measurements))
    ]
    bounds = [(min(values), max(values)) for values in zip(*known)]
    origins = table.cols[len(measurements)].has

    def distance(left, right):
        # Keep a large discrepancy in one measurement visible.
        gap = max(
            abs(left[i] - right[i]) / scale for i, scale in enumerate(scales)
        )
        return max(gap, float(left[-1] != right[-1]))

    def upper_tail(values, fraction, floor):
        if not values:
            return floor
        ordered = sorted(values)
        index = ceil(fraction * len(ordered)) - 1
        return max(floor, ordered[index])

    nearest = [float("inf")] * len(known)
    for i, row in enumerate(known):
        for j in range(i):
            gap = distance(row, known[j])
            nearest[i] = min(nearest[i], gap)
            nearest[j] = min(nearest[j], gap)
    distance_limit = upper_tail(nearest if len(known) > 1 else [], 0.98, 0.8)

    # Calibrate MPG errors on cars withheld from their own predictions.
    errors = []
    fold_count = min(4, len(train))
    if fold_count > 1:
        for fold in range(fold_count):
            held_out = train[fold::fold_count]
            reference = [
                car for i, car in enumerate(train) if i % fold_count != fold
            ]
            predictions = guess(reference, held_out)["mpg"]
            errors.extend(
                car["Mpg+"] - mpg for car, mpg in zip(held_out, predictions)
            )
    high_limit = upper_tail(errors, 0.975, 5.0)
    low_limit = upper_tail([-error for error in errors], 0.99, 5.0)

    scores = [2.0] * len(test)
    valid = []
    for index, car in enumerate(test):
        row = tuple(car[name] for name in names)
        if row[-1] is None or any(
            value is None or not isfinite(value) for value in row[:-1]
        ):
            continue
        valid.append((index, car, row))

    predictions = guess(train, [car for _, car, _ in valid])["mpg"]
    for (index, car, row), mpg in zip(valid, predictions):
        joint_score = min(distance(row, other) for other in known) / distance_limit

        # Allow modest extrapolation beyond the observed measurement ranges.
        range_score = max(
            max(lo - value, value - hi, 0.0) / (0.5 * scale)
            for value, (lo, hi), scale in zip(row, bounds, scales)
        )
        origin_score = 2.0 if car["origin"] not in origins else 0.0

        error = car["Mpg+"] - mpg
        claim_score = error / high_limit if error >= 0 else -error / low_limit
        scores[index] = float(max(joint_score, range_score, origin_score, claim_score))

    return {"scores": scores, "flags": [score > 1.0 for score in scores]}
