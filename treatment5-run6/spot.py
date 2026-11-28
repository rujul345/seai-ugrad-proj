from math import isfinite, sqrt

import ezr


def spot(train, test):
    """Score each test car for unusual measurements and MPG claims."""
    if not test:
        return {"scores": [], "flags": []}

    names = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
    origin_index = 3
    mpg_index = 6
    numeric = (0, 1, 2, 4, 5, 6)

    def measurements(car):
        return tuple(car[name] for name in names)

    def invalid(row):
        return (
            row[origin_index] not in (1, 2, 3)
            or any(
                row[index] is None
                or not isfinite(row[index])
                or row[index] <= 0
                for index in numeric
            )
            or not 70 <= row[2] <= 82
            or row[0] != int(row[0])
            or row[2] != int(row[2])
        )

    training_rows = [measurements(car) for car in train]
    table = ezr.Tbl([list(names), *training_rows])
    scales = {
        index: max(ezr.div(table.cols[index]), 1.0)
        for index in numeric
    }
    bounds = {
        index: (
            min(row[index] for row in training_rows),
            max(row[index] for row in training_rows),
        )
        for index in numeric
    } if training_rows else {}

    def score(row, excluded=None):
        if invalid(row):
            return 100.0
        if not training_rows:
            return 0.0

        # Keep each column's distance contribution so it can be omitted
        # when using the other measurements to predict that column.
        peers = []
        for peer_index, peer in enumerate(training_rows):
            if peer_index == excluded:
                continue
            gaps = [0.0] * len(names)
            gaps[origin_index] = 0.35 * (row[origin_index] != peer[origin_index])
            for index in numeric:
                difference = (row[index] - peer[index]) / scales[index]
                gaps[index] = min(abs(difference), 10.0) ** 2
            peers.append((sum(gaps), gaps, peer))

        highest = 0.0
        for index in numeric:
            low, high = bounds[index]
            outside = max(low - row[index], row[index] - high, 0.0)
            highest = max(highest, 4.0 * outside / scales[index])
            if not peers:
                continue

            neighbors = sorted(
                (max(0.0, total - gaps[index]), peer[index])
                for total, gaps, peer in peers
            )
            cutoff = neighbors[min(11, len(neighbors) - 1)][0]
            nearby = [
                (value, 1.0 / (0.25 + distance))
                for distance, value in neighbors
                if distance <= cutoff + 1e-12
            ]
            total_weight = sum(weight for _, weight in nearby)
            expected = sum(value * weight for value, weight in nearby) / total_weight
            variance = sum(
                weight * (value - expected) ** 2 for value, weight in nearby
            ) / total_weight
            spread = sqrt(variance + (0.20 * scales[index]) ** 2)
            residual = (row[index] - expected) / spread
            # Give extra weight to unusually high fuel-efficiency claims.
            deviation = 1.25 * residual if index == mpg_index and residual > 0 else abs(residual)
            highest = max(highest, deviation)

        return float(min(highest, 99.0))

    # Calibrate against whole-car scores from leave-one-out training predictions.
    threshold = 3.0
    if len(training_rows) >= 20:
        baseline = sorted(score(row, index) for index, row in enumerate(training_rows))
        threshold = min(99.0, max(threshold, baseline[int(0.95 * len(baseline))]))

    scores = [score(measurements(car)) for car in test]
    return {"scores": scores, "flags": [value > threshold for value in scores]}
