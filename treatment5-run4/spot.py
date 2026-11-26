from math import isfinite, sqrt
from statistics import median

import ezr


def spot(train, test):
    """Score measurement anomalies and MPG claims against comparable cars."""
    if not test:
        return {"scores": [], "flags": []}
    if not train:
        return {"scores": [0.0] * len(test), "flags": [False] * len(test)}

    names = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+", "origin")
    numeric = range(len(names) - 1)
    rows = [tuple(car[name] for name in names) for car in train]
    table = ezr.Tbl([list(names), *rows])
    scales = [ezr.div(table.cols[i]) or 1.0 for i in numeric]
    bounds = [(min(values), max(values)) for values in zip(*(row[:-1] for row in rows))]
    cylinders = {row[0] for row in rows}
    origins = {row[-1] for row in rows}
    weights = (0.35, 1.0, 0.8, 1.0, 0.35, 0.65)
    floors = (0.5, 6.0, 1.0, 100.0, 0.6, 2.5)
    neighbor_count = 13

    def residuals(query, references):
        """Predict each measurement from neighbors chosen without that measurement."""
        observed = [i for i in numeric if query[i] is not None and isfinite(query[i])]
        distances = []
        for row in references:
            gaps = [0.0] * len(numeric)
            for i in observed:
                gap = (query[i] - row[i]) / scales[i]
                gaps[i] = weights[i] * min(abs(gap), 12.0) ** 2
            origin_gap = 0.35 * (query[-1] is not None and query[-1] != row[-1])
            distances.append((sum(gaps) + origin_gap, gaps, row))

        scores = [0.0] * len(numeric)
        for i in observed:
            neighbors = sorted(
                ((round(total - gaps[i], 12), row[i]) for total, gaps, row in distances),
                key=lambda pair: pair[0],
            )
            if not neighbors:
                continue
            cutoff = neighbors[min(neighbor_count, len(neighbors)) - 1][0]
            values = [value for distance, value in neighbors if distance <= cutoff]
            center = median(values)
            spread = max(floors[i], 1.4826 * median(abs(value - center) for value in values))
            scores[i] = abs(query[i] - center) / spread
        return scores

    # Estimate the false-alarm tail using cars scored without their own measurements.
    calibration = [
        residuals(row, rows[:index] + rows[index + 1:])
        for index, row in enumerate(rows)
    ] if len(rows) >= 30 else []
    limits = [3.5] * len(numeric)
    if calibration:
        for i in numeric:
            ordered = sorted(scores[i] for scores in calibration)
            limits[i] = max(3.0, ordered[int(0.98 * (len(ordered) - 1))])
        combined = sorted(
            max(score / limit for score, limit in zip(scores, limits))
            for scores in calibration
        )
        cutoff = max(1.0, combined[int(0.97 * (len(combined) - 1))])
    else:
        cutoff = 1.0

    scores = []
    flags = []
    for car in test:
        query = tuple(car[name] for name in names)
        if any(query[i] is None or not isfinite(query[i]) for i in numeric):
            scores.append(4.0)
            flags.append(True)
            continue

        local = residuals(query, rows)
        score = max(value / limit for value, limit in zip(local, limits)) / cutoff

        # An isolated measurement can be suspicious even if local variation is high.
        for i, (low, high) in enumerate(bounds):
            outside = max(low - query[i], query[i] - high, 0.0)
            margin = max(floors[i], 0.12 * scales[i])
            score = max(score, outside / margin)

        if query[-1] not in origins or (len(rows) >= 30 and query[0] not in cylinders):
            score = max(score, 2.0)

        scores.append(float(score))
        flags.append(score > 1.0)

    return {"scores": scores, "flags": flags}
