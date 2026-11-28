import numpy as np


def spot(train, test):
    """Score unusual measurements and MPG claims against observed cars."""
    if not test:
        return {"scores": [], "flags": []}

    names = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")

    def measurements(cars):
        return np.array(
            [[car[name] for name in names] for car in cars], dtype=float
        ).reshape(-1, len(names))

    observed = measurements(train)
    incoming = measurements(test)
    known = np.isfinite(incoming)
    invalid = ~known | (incoming <= 0)
    invalid[:, 0] |= incoming[:, 0] != np.floor(incoming[:, 0])
    years = incoming[:, 2]
    invalid[:, 2] |= (years < 70) | (years > 82) | (years != np.floor(years))
    invalid[:, 3] |= ~np.isin(incoming[:, 3], (1, 2, 3))
    scores = 2.0 * invalid.any(axis=1)

    if len(observed):
        low = observed.min(axis=0)
        high = observed.max(axis=0)
        q1, q3 = np.percentile(observed, [25, 75], axis=0)
        spread = np.maximum(q3 - q1, 0.1 * (high - low))
        spread = np.where(spread > 0, spread, np.maximum(0.05 * abs(low), 1.0))

        # Allow some extrapolation beyond the smallest and largest clean values.
        for column in (0, 1, 4, 5, 6):
            values = np.where(known[:, column], incoming[:, column], low[column])
            excess = np.maximum(low[column] - values, values - high[column])
            scores = np.maximum(scores, excess / (0.2 * spread[column]))

    if len(observed) >= 8:
        neighbors = min(15, max(3, len(observed) // 10))
        # Estimate each measurement from the other vehicle characteristics.
        # Only the MPG check uses MPG, and only as the value being checked.
        for target in (0, 1, 4, 5, 6):
            predictors = [column for column in range(6) if column != target]
            clean_distances = np.zeros((len(observed), len(observed)))
            test_distances = np.zeros((len(incoming), len(observed)))

            for column in predictors:
                reference = observed[:, column]
                usable = ~invalid[:, column]
                values = np.where(usable, incoming[:, column], reference[0])
                if column == 3:
                    clean_distances += 0.25 * (reference[:, None] != reference)
                    test_distances += 0.25 * (
                        usable[:, None] & (values[:, None] != reference)
                    )
                else:
                    clean_distances += (
                        (reference[:, None] - reference) / spread[column]
                    ) ** 2
                    test_distances += (
                        (values[:, None] - reference) / spread[column]
                    ) ** 2 * usable[:, None]

            np.fill_diagonal(clean_distances, np.inf)
            clean_neighbors = np.argsort(
                clean_distances, axis=1, kind="stable"
            )[:, :neighbors]
            test_neighbors = np.argsort(
                test_distances, axis=1, kind="stable"
            )[:, :neighbors]

            reference = observed[:, target]
            clean_expected = np.median(reference[clean_neighbors], axis=1)
            test_expected = np.median(reference[test_neighbors], axis=1)
            clean_errors = np.abs(reference - clean_expected)
            # Calibrate on leave-one-out errors to account for natural variation.
            tolerance = max(
                float(np.percentile(clean_errors, 98.5)),
                4.0 * float(np.median(clean_errors)),
                0.15 * spread[target],
            )
            values = np.where(known[:, target], incoming[:, target], test_expected)
            scores = np.maximum(scores, np.abs(values - test_expected) / tolerance)

    return {"scores": scores.tolist(), "flags": (scores > 1.0).tolist()}
