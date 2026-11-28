from math import isfinite
from statistics import median

import ezr


def spot(train, test):
    """Score unusual measurements and MPG claims in test order."""
    names = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
    floors = (1.0, 12.0, 1.0, 1.0, 180.0, 1.5, 3.0)
    threshold = 3.0

    reference = [tuple(car[name] for name in names) for car in train]
    table = ezr.Tbl([list(names), *reference])
    bounds = [(min(values), max(values)) for values in zip(*reference)]
    scales = [
        floors[at] if at == 3 else max(floors[at], ezr.div(col))
        for at, col in table.cols.items()
    ]
    cylinders = {row[0] for row in reference}
    scores = []

    for car in test:
        row = tuple(car[name] for name in names)
        valid = tuple(
            value is not None and isfinite(value) and value > 0
            for value in row
        )
        score = 0.0 if all(valid) else 6.0

        if row[3] not in (1, 2, 3):
            score = max(score, 6.0)
        for at in (0, 2):
            if valid[at] and row[at] != int(row[at]):
                score = max(score, 6.0)
        if cylinders and valid[0] and row[0] not in cylinders:
            score = max(score, 3.0 + min(abs(row[0] - n) for n in cylinders))

        # Measure excursions beyond the training range in the original units.
        for at, (low, high) in enumerate(bounds):
            if at == 3 or not valid[at]:
                continue
            excess = max(low - row[at], row[at] - high)
            if excess > 0:
                score = max(score, 2.0 + 4.0 * excess / scales[at])

        if len(reference) >= 3:
            for target in (1, 4, 5, 6):
                if not valid[target]:
                    continue

                # Use other measurements as context. An MPG claim does not
                # influence the peer group used to check any measurement.
                predictors = [
                    at for at in range(6) if at != target and valid[at]
                ]
                distances = []
                for known in reference:
                    distance = sum(
                        0.15 * (row[at] != known[at]) if at == 3
                        else min(3.0, abs(row[at] - known[at]) / scales[at]) ** 2
                        for at in predictors
                    )
                    distances.append((distance, known[target]))

                distances.sort()
                cutoff = distances[min(11, len(distances) - 1)][0]
                nearby = [value for distance, value in distances if distance <= cutoff]
                center = median(nearby)
                spread = max(
                    floors[target],
                    1.4826 * median(abs(value - center) for value in nearby),
                )
                residual = abs(row[target] - center)
                if target == 6 and row[target] < center:
                    residual *= 0.8
                score = max(score, residual / spread)

        scores.append(float(score))

    return {"scores": scores, "flags": [score >= threshold for score in scores]}
