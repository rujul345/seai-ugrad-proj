import numpy as np

from guess import guess


def spot(train, test):
    """Return one suspicion score and flag per test car, in input order."""
    if not test:
        return {"scores": [], "flags": []}

    measurements = ("Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    categories = ("Clndrs", "origin")
    observed = {
        name: {car[name] for car in train}
        for name in categories
    }

    scores = []
    valid_indices = []
    for index, car in enumerate(test):
        invalid = sum(
            car[name] is None or not np.isfinite(car[name]) or car[name] <= 0
            for name in measurements
        )
        invalid += sum(
            car[name] is None
            or (bool(train) and car[name] not in observed[name])
            for name in categories
        )
        scores.append(2.0 * invalid)
        if not invalid:
            valid_indices.append(index)

    if train and valid_indices:
        candidates = [test[index] for index in valid_indices]
        reference = np.array(
            [[car[name] for name in measurements] for car in train],
            dtype=float,
        )
        values = np.array(
            [[car[name] for name in measurements] for car in candidates],
            dtype=float,
        )
        low = reference.min(axis=0)
        high = reference.max(axis=0)
        quartiles = np.percentile(reference, [25, 75], axis=0)
        spread = np.maximum(quartiles[1] - quartiles[0], (high - low) / 4)
        spread = np.maximum(spread, 1.0)

        # A large departure in any one measurement should remain visible.
        outside = np.maximum(low - values, values - high)
        range_scores = np.maximum(outside, 0).max(axis=1)
        range_scores = (np.maximum(outside, 0) / (0.1 * spread)).max(axis=1)

        combined_scores = range_scores
        if len(train) >= 2:
            reference_categories = np.array(
                [[car[name] for name in categories] for car in train]
            )

            def distances(rows, numeric):
                symbolic = np.array(
                    [[car[name] for name in categories] for car in rows]
                )
                differences = np.abs(
                    (numeric[:, None, :] - reference[None, :, :]) / spread
                )
                mismatches = symbolic[:, None, :] != reference_categories[None, :, :]
                return differences.sum(axis=2) + mismatches.sum(axis=2)

            # Calibrate the neighborhood distance without self-matches.
            neighbor = min(3, len(train) - 1) - 1
            baseline = distances(train, reference)
            np.fill_diagonal(baseline, np.inf)
            clean_distances = np.partition(baseline, neighbor, axis=1)[:, neighbor]
            distance_limit = max(0.5, np.quantile(clean_distances, 0.97))
            candidate_distances = distances(candidates, values)
            local_scores = (
                np.partition(candidate_distances, neighbor, axis=1)[:, neighbor]
                / distance_limit
            )
            combined_scores = np.maximum(combined_scores, local_scores)

        if len(train) >= 10:
            # Use held-out errors to estimate how far a clean MPG can be
            # from its prediction. Sort by ID to make the folds repeatable.
            ordered = sorted(train, key=lambda car: car["car_id"])
            residuals = []
            for fold in range(5):
                held_out = ordered[fold::5]
                fitting = [
                    car for index, car in enumerate(ordered) if index % 5 != fold
                ]
                predicted = guess(fitting, held_out)["mpg"]
                residuals.extend(
                    abs(car["Mpg+"] - estimate)
                    for car, estimate in zip(held_out, predicted)
                )
            error_limit = max(3.0, np.quantile(residuals, 0.97))
            predicted = np.array(guess(ordered, candidates)["mpg"])
            mpg_scores = np.abs(values[:, -1] - predicted) / error_limit
            combined_scores = np.maximum(combined_scores, mpg_scores)

        for index, score in zip(valid_indices, combined_scores):
            scores[index] = float(score)

    return {"scores": scores, "flags": [score > 1.0 for score in scores]}
