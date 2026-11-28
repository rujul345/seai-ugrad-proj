import numpy as np

from guess import guess


def spot(train, test):
    """Score each test car and flag unusual measurements or MPG claims."""
    if not test or not train:
        return {"scores": [0.0] * len(test), "flags": [False] * len(test)}

    columns = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    reference = np.array(
        [[car[column] for column in columns] for car in train], dtype=float
    )
    observed = np.array(
        [[car[column] for column in columns] for car in test], dtype=float
    )
    missing = ~np.isfinite(observed)
    observed = np.where(missing, np.median(reference, axis=0), observed)

    low = reference.min(axis=0)
    high = reference.max(axis=0)
    lower_quartile, upper_quartile = np.quantile(reference, [0.25, 0.75], axis=0)
    spans = upper_quartile - lower_quartile
    spans = np.where(spans > 0, spans, np.maximum(high - low, 1.0))
    reference_origins = np.array([car["origin"] for car in train], dtype=object)
    test_origins = np.array([car["origin"] for car in test], dtype=object)

    def peer_errors(values, origins, leave_one_out=False):
        errors = np.zeros_like(values)
        available = len(train) - int(leave_one_out)
        if available == 0:
            return errors

        k = min(7, available)
        gaps = np.abs(values[:, None, :] - reference[None, :, :]) / spans
        origin_gaps = origins[:, None] != reference_origins[None, :]

        for target in range(len(columns)):
            # Check each measurement against peers selected without it.
            # MPG never influences which peers check another measurement.
            predictors = [index for index in range(5) if index != target]
            distances = gaps[:, :, predictors].mean(axis=2) + origin_gaps * 0.2
            if leave_one_out:
                np.fill_diagonal(distances, np.inf)
            neighbors = np.argsort(distances, axis=1, kind="stable")[:, :k]
            expected = np.median(reference[neighbors, target], axis=1)
            errors[:, target] = np.abs(values[:, target] - expected)

        return errors

    reference_errors = peer_errors(reference, reference_origins, leave_one_out=True)
    test_errors = peer_errors(observed, test_origins)
    error_scales = np.maximum(
        np.quantile(reference_errors, 0.90, axis=0), spans * 0.1
    )
    reference_scores = (reference_errors / error_scales).max(axis=1)
    test_scores = (test_errors / error_scales).max(axis=1)

    if len(train) > 1:
        # Use held-out prediction errors to calibrate the existing MPG model.
        fold_count = min(5, len(train))
        mpg_errors = np.empty(len(train))
        for fold in range(fold_count):
            held_out = range(fold, len(train), fold_count)
            examples = [car for index, car in enumerate(train)
                        if index % fold_count != fold]
            predictions = guess(examples, [train[index] for index in held_out])["mpg"]
            for index, prediction in zip(held_out, predictions):
                mpg_errors[index] = abs(reference[index, -1] - prediction)

        features = [
            {
                "Clndrs": row[0],
                "Volume": row[1],
                "Model": row[2],
                "origin": car["origin"],
            }
            for row, car in zip(observed, test)
        ]
        mpg_predictions = guess(train, features)["mpg"]
        mpg_scale = max(float(np.quantile(mpg_errors, 0.90)), 1.0)
        reference_scores = np.maximum(reference_scores, mpg_errors / mpg_scale)
        test_scores = np.maximum(
            test_scores, np.abs(observed[:, -1] - mpg_predictions) / mpg_scale
        )

    threshold = max(float(np.quantile(reference_scores, 0.97)), 1.5)
    range_excess = np.maximum(np.maximum(low - observed, observed - high), 0.0)
    test_scores = np.maximum(test_scores, (range_excess / error_scales).max(axis=1))

    known_cylinders = set(reference[:, 0])
    known_origins = set(reference_origins)
    scores = []
    flags = []
    for index, car in enumerate(test):
        score = float(test_scores[index])
        if (
            missing[index].any()
            or car["Clndrs"] not in known_cylinders
            or car["origin"] not in known_origins
            or not float(observed[index, 2]).is_integer()
        ):
            score = max(score, threshold + 1.0)
        scores.append(score)
        flags.append(score > threshold)

    return {"scores": scores, "flags": flags}
