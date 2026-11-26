from math import isfinite, sqrt

import numpy as np

from guess import guess


_NUMERIC = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
_CATEGORIES = ("Clndrs", "origin")
_FIELDS = (*_NUMERIC, "origin")
_MPG_INPUTS = ("Clndrs", "Volume", "Model", "origin")


def _measurement_scores(reference, observed, low, high, scale):
    outside = np.maximum(low - observed, observed - high)
    scores = np.maximum(outside, 0.0).max(axis=1) / 1.0
    for index, name in enumerate(_FIELDS):
        if name in _CATEGORIES:
            known = np.isin(observed[:, index], reference[:, index])
            scores = np.maximum(scores, np.where(known, 0.0, 2.0))
        else:
            scores = np.maximum(
                scores, outside[:, index] / (0.1 * scale[index])
            )
    return scores


def _neighbor_distances(observed, reference, scale, leave_one_out=False):
    differences = (observed[:, None, :] - reference[None, :, :]) / scale
    origin = _FIELDS.index("origin")
    differences[:, :, origin] = 0.35 * (differences[:, :, origin] != 0)
    distances = np.linalg.norm(differences, axis=2)
    if leave_one_out:
        np.fill_diagonal(distances, np.inf)

    # Average nearby distances so that one matching record cannot hide an outlier.
    count = min(3, len(reference) - int(leave_one_out))
    nearest = np.partition(distances, count - 1, axis=1)[:, :count]
    return nearest.mean(axis=1)


def _mpg_scores(train, test, low, high):
    if len(train) < 6:
        return np.zeros(len(test))

    # Estimate normal prediction errors on cars held out of each fit.
    errors = []
    for fold in range(3):
        held_out = train[fold::3]
        fitting = [car for index, car in enumerate(train) if index % 3 != fold]
        predictions = guess(fitting, held_out)["mpg"]
        errors.extend(
            car["Mpg+"] - prediction
            for car, prediction in zip(held_out, predictions)
        )

    # Bound inputs to the fitted domain before predicting. The measurement
    # score still uses the original values.
    bounded = [
        {
            name: min(
                max(car[name], float(low[_FIELDS.index(name)])),
                float(high[_FIELDS.index(name)]),
            )
            for name in _MPG_INPUTS
        }
        for car in test
    ]
    predictions = guess(train, bounded)["mpg"]
    residuals = np.array(
        [car["Mpg+"] - prediction for car, prediction in zip(test, predictions)]
    )
    upper_limit = max(5.0, float(np.quantile(errors, 0.97)))
    lower_limit = max(5.0, float(-np.quantile(errors, 0.02)))
    return np.maximum(residuals / upper_limit, -residuals / lower_limit)


def spot(train, test):
    """Return one suspicion score and flag per test car, in input order."""
    scores = [0.0] * len(test)
    valid_indices = []
    for index, car in enumerate(test):
        if all(car.get(name) is not None and isfinite(car[name]) for name in _FIELDS):
            valid_indices.append(index)
        else:
            scores[index] = 2.0

    if train and valid_indices:
        valid_cars = [test[index] for index in valid_indices]
        reference = np.array([[car[name] for name in _FIELDS] for car in train], dtype=float)
        observed = np.array([[car[name] for name in _FIELDS] for car in valid_cars], dtype=float)
        low = reference.min(axis=0)
        high = reference.max(axis=0)
        lower, upper = np.quantile(reference, [0.1, 0.9], axis=0)
        scale = np.maximum(upper - lower, np.maximum(0.1 * (high - low), 1.0))

        severity = _measurement_scores(reference, observed, low, high, scale)
        if len(train) >= 4:
            baseline = _neighbor_distances(reference, reference, scale, leave_one_out=True)
            limit = max(0.2, float(np.quantile(baseline, 0.98)))
            severity = np.maximum(
                severity, _neighbor_distances(observed, reference, scale) / limit
            )

        severity = np.maximum(severity, _mpg_scores(train, valid_cars, low, high))
        for index, score in zip(valid_indices, severity):
            scores[index] = float(score)

    return {"scores": scores, "flags": [score > 1.0 for score in scores]}
