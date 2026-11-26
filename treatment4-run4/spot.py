from math import isfinite, sqrt

import numpy as np

from guess import guess


def spot(train, test):
    """Score test cars for unusual measurements and suspicious MPG claims."""
    if not test:
        return {"scores": [], "flags": []}

    numeric = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    minimum_scales = np.array([1.0, 12.0, 1.5, 150.0, 1.0, 2.5])
    valid_origins = (1, 2, 3)
    valid_cylinders = (3, 4, 5, 6, 8)

    def invalid_measurement(car):
        if car["origin"] not in valid_origins:
            return True
        if any(car[key] is None or not isfinite(car[key]) for key in numeric):
            return True
        return (
            car["Clndrs"] not in valid_cylinders
            or car["Model"] not in range(70, 83)
            or any(car[key] <= 0 for key in ("Volume", "Lbs-", "Acc+", "Mpg+"))
        )

    scores = [8.0 if invalid_measurement(car) else 0.0 for car in test]
    usable = [index for index, score in enumerate(scores) if score == 0.0]

    if train and usable:
        measurements = np.array(
            [[car[key] for key in numeric] for car in train], dtype=float
        )
        origins = np.array([car["origin"] for car in train])
        low, q25, q75, high = np.percentile(
            measurements, [0, 25, 75, 100], axis=0
        )
        scales = np.maximum((q75 - q25) / 1.349, minimum_scales)
        range_padding = np.maximum(0.15 * (high - low), minimum_scales)
        neighbor_count = min(len(train), 18)

        for index in usable:
            car = test[index]
            values = np.array([car[key] for key in numeric], dtype=float)
            outside = np.maximum(low - values, values - high)
            score = float(max(0.0, np.max(outside / range_padding)))

            if neighbor_count >= 8:
                deltas = (measurements - values) / scales
                # Cap each contribution so one typo cannot dominate the
                # choice of peers for all the other measurements.
                differences = np.minimum(deltas ** 2, 9.0)
                origin_penalty = 0.75 * (origins != car["origin"])
                for column in range(len(numeric)):
                    # Leave the measurement being scored out of peer selection.
                    other_columns = np.arange(len(numeric)) != column
                    distances = (
                        differences[:, other_columns].sum(axis=1) + origin_penalty
                    )
                    nearest = np.argsort(distances, kind="stable")[:neighbor_count]
                    peers = measurements[nearest, column]
                    center = np.median(peers)
                    spread = 1.4826 * np.median(np.abs(peers - center))
                    scale = max(spread, minimum_scales[column])
                    # Give unusual measurements more leeway if close peers
                    # are scarce.
                    scale *= sqrt(1.0 + np.median(distances[nearest]) / 5.0)
                    score = max(score, float(abs(values[column] - center) / scale))

            scores[index] = score

        if len(train) >= 20:
            # Use held-out errors to calibrate the same MPG predictor used
            # for the test cars. ID ordering makes the folds deterministic.
            ordered = sorted(train, key=lambda car: car["car_id"])
            errors = []
            for fold in range(5):
                held_out = ordered[fold::5]
                examples = [
                    car for index, car in enumerate(ordered) if index % 5 != fold
                ]
                predictions = guess(examples, held_out)["mpg"]
                errors.extend(
                    car["Mpg+"] - prediction
                    for car, prediction in zip(held_out, predictions)
                )

            center = float(np.median(errors))
            spread = float(np.median(np.abs(np.asarray(errors) - center)))
            scale = max(2.5, 1.4826 * spread)
            predictions = guess(train, [test[index] for index in usable])["mpg"]
            for index, prediction in zip(usable, predictions):
                residual = test[index]["Mpg+"] - prediction - center
                # Apply a lower threshold to claims above the expected MPG.
                claim_score = abs(residual) / scale
                if residual > 0:
                    claim_score *= 1.2
                scores[index] = float(max(scores[index], claim_score))

    return {"scores": scores, "flags": [score >= 4.0 for score in scores]}
