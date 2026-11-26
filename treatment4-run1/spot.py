import math

import numpy as np

from choose import _FEATURES, _GOALS
from guess import guess


_NUMERIC = tuple(name for name in (*_FEATURES, *_GOALS) if name[0].isupper())
_DISCRETE = ("Clndrs", "Model", "origin")


def _usable(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _local_errors(values, distances, floor, neighbors):
    nearest = np.argsort(distances, axis=1, kind="stable")[:, :neighbors]
    nearby = values[nearest]
    center = np.median(nearby, axis=1)
    spread = 1.4826 * np.median(np.abs(nearby - center[:, None]), axis=1)
    return center, np.maximum(spread, floor)


def spot(train, test):
    """Return one suspicion score and flag per test car, in input order."""
    if not test:
        return {"scores": [], "flags": []}
    if not train:
        return {"scores": [0.0] * len(test), "flags": [False] * len(test)}

    reference = np.array([[car[name] for name in _NUMERIC] for car in train],
                         dtype=float)
    low = reference.min(axis=0)
    high = reference.max(axis=0)
    span = np.maximum(high - low, 1.0)
    median = np.median(reference, axis=0)
    rows = np.array([
        [car[name] if _usable(car.get(name)) else median[j]
         for j, name in enumerate(_NUMERIC)]
        for car in test
    ], dtype=float)
    known = {name: {car[name] for car in train} for name in _DISCRETE}
    scores = np.array([
        2.0 if (
            any(not _usable(car.get(name)) for name in _NUMERIC)
            or any(car.get(name) not in known[name] for name in _DISCRETE)
        ) else 0.0
        for car in test
    ])

    outside = np.maximum(np.maximum(low - rows, rows - high), 0.0) / span
    scores = np.maximum(scores, 10.0 * outside.max(axis=1))

    count = len(train)
    if count >= 8:
        origin = np.array([car["origin"] for car in train])
        test_origin = np.array([car.get("origin") for car in test])
        train_gaps = np.abs(reference[:, None, :] - reference[None, :, :]) / span
        test_gaps = np.abs(rows[:, None, :] - reference[None, :, :]) / span
        train_distance = train_gaps.sum(axis=2) + 0.5 * (
            origin[:, None] != origin[None, :]
        )
        test_distance = test_gaps.sum(axis=2) + 0.5 * (
            test_origin[:, None] != origin[None, :]
        )
        neighbors = min(12, count - 1)

        # Compare each measurement with cars matched on the other columns.
        for j in range(len(_NUMERIC)):
            distances = train_distance - train_gaps[:, :, j]
            np.fill_diagonal(distances, np.inf)
            floor = 0.04 * span[j]
            center, scale = _local_errors(
                reference[:, j], distances, floor, neighbors
            )
            errors = np.abs(reference[:, j] - center) / scale
            cutoff = max(3.0, float(np.quantile(errors, 0.99)))
            center, scale = _local_errors(
                reference[:, j], test_distance - test_gaps[:, :, j],
                floor, neighbors
            )
            scores = np.maximum(scores, np.abs(rows[:, j] - center) / scale / cutoff)

        # Calibrate unusually high MPG against predictions for held-out cars.
        ordered = sorted(train, key=lambda car: (car["Mpg+"], car["car_id"]))
        residuals = []
        for fold in range(5):
            held_out = ordered[fold::5]
            fit = [car for i, car in enumerate(ordered) if i % 5 != fold]
            predicted = guess(fit, held_out)["mpg"]
            residuals.extend(
                car["Mpg+"] - mpg for car, mpg in zip(held_out, predicted)
            )

        valid = [
            i for i, car in enumerate(test)
            if all(_usable(car.get(name)) for name in (*_FEATURES, "Mpg+"))
            and all(abs(car[name]) < 1e30 for name in _FEATURES)
        ]
        if valid:
            cutoff = max(3.0, float(np.quantile(residuals, 0.975)))
            predicted = guess(train, [test[i] for i in valid])["mpg"]
            for i, mpg in zip(valid, predicted):
                scores[i] = max(scores[i], (test[i]["Mpg+"] - mpg) / cutoff)

    return {
        "scores": [float(score) for score in scores],
        "flags": [bool(score > 1.0) for score in scores],
    }
