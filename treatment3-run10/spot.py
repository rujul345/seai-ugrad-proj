import numpy as np


def spot(train, test):
    """Return anomaly scores and flags for the test cars in input order."""
    if not test:
        return {"scores": [], "flags": []}
    if not train:
        return {"scores": [0.0] * len(test), "flags": [False] * len(test)}

    columns = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")

    def measurements(cars):
        return np.asarray(
            [[car[column] for column in columns] for car in cars], dtype=float
        )

    reference = measurements(train)
    incoming = measurements(test)
    missing = ~np.isfinite(incoming)

    low = reference.min(axis=0)
    high = reference.max(axis=0)
    span = high - low
    scale = np.maximum(
        np.percentile(reference, 90, axis=0)
        - np.percentile(reference, 10, axis=0),
        np.maximum(0.25 * span, 1.0),
    )
    incoming = np.where(missing, np.median(reference, axis=0), incoming)

    # Measure how far values extend beyond the envelope of the clean inventory.
    excess = np.maximum(np.maximum(low - incoming, incoming - high), 0.0)
    scores = (excess / np.maximum(0.10 * span, 1.0)).max(axis=1)
    invalid = missing.any(axis=1)
    invalid |= ~np.isin(incoming[:, 0], (3, 4, 5, 6, 8))
    invalid |= (incoming[:, 2] < 70) | (incoming[:, 2] > 82)
    invalid |= incoming[:, 2] != np.floor(incoming[:, 2])
    invalid |= ~np.isin(incoming[:, 3], (1, 2, 3))
    invalid |= (incoming[:, [1, 4, 5, 6]] <= 0).any(axis=1)
    scores = np.maximum(scores, 2.0 * invalid)

    if len(reference) >= 8:
        rows = np.concatenate((reference, incoming), axis=0)
        differences = np.abs(rows[:, None, :] - reference[None, :, :]) / scale
        for column in (0, 3):
            differences[:, :, column] = rows[:, None, column] != reference[
                None, :, column
            ]

        # Predict each measurement from comparable cars without using the
        # measurement being checked to select those cars.
        predictors = {
            0: (1, 2, 3, 4),
            1: (0, 2, 3, 4),
            2: (0, 1, 3, 4, 5, 6),
            4: (0, 1, 2, 3, 5),
            5: (0, 1, 2, 3, 4),
            6: (0, 1, 2, 3, 4, 5),
        }
        neighbor_count = min(8, len(reference) - 1)
        reference_indices = np.arange(len(reference))
        residual_scores = []

        for target, features in predictors.items():
            distances = differences[:, :, features].mean(axis=2)
            distances[reference_indices, reference_indices] = np.inf
            neighbors = np.argsort(distances, axis=1, kind="stable")[
                :, :neighbor_count
            ]
            neighbor_distances = np.take_along_axis(distances, neighbors, axis=1)
            weights = (0.05 + neighbor_distances) ** -2
            predicted = np.average(reference[neighbors, target], weights=weights, axis=1)
            residual = rows[:, target] - predicted
            error = np.abs(residual)
            clean_error = error[:len(reference)]
            normal_error = max(np.percentile(clean_error, 90), 0.05 * scale[target])
            residual_scores.append(error / normal_error)

            if target == 6:
                # Calibrate unusually high fuel-efficiency claims on their own tail.
                high_error = np.maximum(residual, 0.0)
                normal_high = max(
                    np.percentile(high_error[:len(reference)], 90), 1.0
                )
                residual_scores.append(high_error / normal_high)

        # Calibrate the strongest signal per car using leave-one-out errors,
        # accounting for the number of measurements checked on each car.
        strongest = np.max(residual_scores, axis=0)
        cutoff = max(1.0, np.percentile(strongest[:len(reference)], 95))
        scores = np.maximum(scores, strongest[len(reference):] / cutoff)

    return {
        "scores": [float(score) for score in scores],
        "flags": [bool(score > 1.0) for score in scores],
    }
