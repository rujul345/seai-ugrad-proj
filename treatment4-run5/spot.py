import random
from math import isfinite

import numpy as np

from guess import guess


def spot(train, test):
    """Return anomaly scores and flags in the same order as test."""
    if not test:
        return {"scores": [], "flags": []}
    if not train:
        return {"scores": [0.0] * len(test), "flags": [False] * len(test)}

    measurements = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+")
    columns = (*measurements, "origin", "Mpg+")
    cylinders = {car["Clndrs"] for car in train}
    origins = {car["origin"] for car in train}

    reference = np.asarray(
        [[car[name] for name in measurements] for car in train], dtype=float
    )
    low = reference.min(axis=0)
    high = reference.max(axis=0)
    q1, q3 = np.quantile(reference, [0.25, 0.75], axis=0)
    scale = np.maximum(q3 - q1, (high - low) / 4)
    scale = np.where(scale > 0, scale, 1.0)
    reference_origins = np.asarray([car["origin"] for car in train])

    size = len(train)
    neighbors = min(3, max(1, size - 1))

    def distances(values, origin):
        numeric = np.max(np.abs(reference - values) / scale, axis=1)
        return np.hypot(numeric, 0.35 * (reference_origins != origin))

    def neighborhood_score(gaps):
        closest = np.partition(gaps, neighbors - 1)[:neighbors]
        return float(closest.mean())

    # Leave each reference car out when measuring typical neighbor distances.
    local_scores = []
    if size > 1:
        for index, values in enumerate(reference):
            gaps = distances(values, reference_origins[index])
            gaps[index] = np.inf
            local_scores.append(neighborhood_score(gaps))
    local_limit = max(
        0.25, float(np.quantile(local_scores, 0.98)) if local_scores else 0.0
    )

    scores = [0.0] * len(test)
    valid = []
    for index, car in enumerate(test):
        if any(car[name] is None or not isfinite(car[name]) for name in columns):
            scores[index] = 3.0
            continue

        values = np.asarray([car[name] for name in measurements], dtype=float)
        outside = np.maximum(low - values, values - high)
        range_score = float(np.max(outside / scale)) / 0.20
        category_score = 2.0 if (
            car["Clndrs"] not in cylinders or car["origin"] not in origins
        ) else 0.0
        local_score = neighborhood_score(distances(values, car["origin"]))
        scores[index] = max(category_score, range_score, local_score / local_limit)

        # The MPG model expects inputs on the scale of ordinary yard records.
        if range_score <= 1.0 and category_score == 0.0:
            valid.append(index)

    if valid:
        # Estimate prediction error on cars excluded from each model fit.
        errors = []
        if size >= 10:
            order = list(range(size))
            random.shuffle(order)
            for fold in range(5):
                held_out = [train[index] for index in order[fold::5]]
                fitting = [
                    train[index] for position, index in enumerate(order)
                    if position % 5 != fold
                ]
                predicted = guess(fitting, held_out)["mpg"]
                errors.extend(
                    abs(car["Mpg+"] - mpg)
                    for car, mpg in zip(held_out, predicted)
                )

        mpg_limit = max(5.0, float(np.quantile(errors, 0.97)) if errors else 0.0)
        predicted = guess(train, [test[index] for index in valid])["mpg"]
        for index, mpg in zip(valid, predicted):
            claim_score = abs(test[index]["Mpg+"] - mpg) / mpg_limit
            scores[index] = max(scores[index], float(claim_score))

    return {"scores": scores, "flags": [score > 1.0 for score in scores]}
