from math import isfinite

import numpy as np

from guess import guess


_MEASUREMENTS = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")


def spot(train, test):
    """Return suspicion scores and flags in the original test order."""
    if not test:
        return {"scores": [], "flags": []}

    scores = np.zeros(len(test))
    invalid = [
        car["origin"] not in (1, 2, 3)
        or any(car[name] is None or not isfinite(car[name])
               for name in _MEASUREMENTS)
        for car in test
    ]
    scores[invalid] = 10.0
    valid_indices = [index for index, bad in enumerate(invalid) if not bad]
    if not train or not valid_indices:
        return {"scores": scores.tolist(), "flags": (scores > 1).tolist()}

    valid = [test[index] for index in valid_indices]
    reference = np.asarray(
        [[car[name] for name in _MEASUREMENTS] for car in train], dtype=float
    )
    measured = np.asarray(
        [[car[name] for name in _MEASUREMENTS] for car in valid], dtype=float
    )
    lower = reference.min(axis=0)
    upper = reference.max(axis=0)
    span = np.maximum(upper - lower, 0.05 * np.maximum(abs(lower), 1))
    outside = np.maximum(lower - measured, measured - upper)
    valid_scores = np.maximum(0, (outside / span).max(axis=1) / 0.10)

    cylinders, years = (
        {car[name] for car in train} for name in ("Clndrs", "Model")
    )
    for index, car in enumerate(valid):
        if (
            car["Clndrs"] != int(car["Clndrs"])
            or car["Model"] != int(car["Model"])
            or (len(train) >= 30 and car["Clndrs"] not in cylinders)
            or (len(train) >= 30 and car["Model"] not in years)
        ):
            valid_scores[index] = max(valid_scores[index], 2.0)

    if len(train) >= 8:
        # Compare each car with nearby reference cars in measurement space.
        origins = np.asarray([car["origin"] for car in train])
        normalized = (reference - lower) / span

        def distances(rows, row_origins):
            differences = (rows[:, None, :] - normalized[None, :, :])
            different_origin = np.asarray(row_origins)[:, None] != origins
            return np.sqrt(
                (differences ** 2).sum(axis=2) + 0.20 ** 2 * different_origin
            )

        reference_distances = distances(normalized, origins)
        np.fill_diagonal(reference_distances, np.inf)
        test_distances = distances(
            (measured - lower) / span, [car["origin"] for car in valid]
        )
        # Two neighbors help distinguish isolated measurements from small groups.
        reference_radius = np.partition(reference_distances, 1, axis=1)[:, 1]
        test_radius = np.partition(test_distances, 1, axis=1)[:, 1]
        radius_limit = max(0.15, float(np.quantile(reference_radius, 0.975)))
        valid_scores = np.maximum(valid_scores, test_radius / radius_limit)

    if len(train) >= 20:
        # Calibrate MPG errors on cars held out of each prediction model.
        ordered = sorted(train, key=lambda car: (car["Mpg+"], car["car_id"]))
        residuals = []
        for fold in range(3):
            held_out = ordered[fold::3]
            fitting = [car for index, car in enumerate(ordered) if index % 3 != fold]
            predicted = guess(fitting, held_out)["mpg"]
            residuals.extend(
                car["Mpg+"] - mpg for car, mpg in zip(held_out, predicted)
            )

        predicted = np.asarray(guess(train, valid)["mpg"])
        error = measured[:, -1] - predicted
        high_limit = max(5.0, float(np.quantile(residuals, 0.975)))
        low_limit = max(5.0, float(-np.quantile(residuals, 0.025)))
        valid_scores = np.maximum(
            valid_scores, np.maximum(error / high_limit, -error / low_limit)
        )

    scores[valid_indices] = valid_scores
    return {"scores": scores.tolist(), "flags": (scores > 1).tolist()}
