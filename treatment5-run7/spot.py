from math import isfinite
from statistics import median

import ezr


_COLUMNS = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
_ORIGIN = _COLUMNS.index("origin")
_NUMERIC = tuple(at for at in range(len(_COLUMNS)) if at != _ORIGIN)

# Minimum local spreads in the original units of the measurements.
_MIN_SPREAD = (0.5, 8.0, 1.0, 0.0, 125.0, 0.8, 2.0)

# Engine size and weight are especially useful for checking an MPG claim.
_MPG_WEIGHTS = (1.0, 2.0, 1.0, 0.25, 2.0, 0.5, 0.0)


def spot(train, test):
    """Score and flag suspicious measurements in test order."""
    if not test or not train:
        return {"scores": [0.0] * len(test), "flags": [False] * len(test)}

    rows = [tuple(car[name] for name in _COLUMNS) for car in train]
    table = ezr.Tbl([list(_COLUMNS), *rows])
    scales = {
        at: max(_MIN_SPREAD[at], ezr.div(table.cols[at]))
        for at in _NUMERIC
    }
    bounds = {
        at: (min(row[at] for row in rows), max(row[at] for row in rows))
        for at in _NUMERIC
    }
    origins = table.cols[_ORIGIN].has

    def score(row, excluded=None):
        valid = tuple(value is not None and isfinite(value) for value in row)
        unusual = 0.0 if all(valid) else 10.0
        if valid[_ORIGIN] and row[_ORIGIN] not in origins:
            unusual = max(unusual, 8.0)

        for at in _NUMERIC:
            if valid[at]:
                low, high = bounds[at]
                excess = max(low - row[at], row[at] - high, 0.0)
                if excess:
                    unusual = max(unusual, 2.0 + 4.0 * excess / scales[at])

        # Reuse the per-column distances across all conditional checks.
        comparisons = []
        for index, other in enumerate(rows):
            if index == excluded:
                continue
            gaps = [0.0] * len(_COLUMNS)
            for at in _NUMERIC:
                if valid[at]:
                    gap = min(10.0, abs(row[at] - other[at]) / scales[at])
                    gaps[at] = gap * gap
            if valid[_ORIGIN] and row[_ORIGIN] != other[_ORIGIN]:
                gaps[_ORIGIN] = 1.0
            comparisons.append((sum(gaps), gaps, other))

        if not comparisons:
            return float(unusual)

        for at in _NUMERIC:
            if not valid[at]:
                continue

            # Exclude the measurement under review from its own comparison.
            # MPG also stays out of the comparisons for other measurements.
            if at == len(_COLUMNS) - 1:
                neighbors = sorted(
                    (
                        sum(weight * gap for weight, gap in zip(_MPG_WEIGHTS, gaps)),
                        other[at],
                    )
                    for _, gaps, other in comparisons
                )
            else:
                neighbors = sorted(
                    (total - gaps[at] - gaps[-1], other[at])
                    for total, gaps, other in comparisons
                )

            cutoff = neighbors[min(11, len(neighbors) - 1)][0]
            values = [value for distance, value in neighbors if distance <= cutoff]
            center = median(values)
            mad = median(abs(value - center) for value in values)
            spread = max(_MIN_SPREAD[at], 0.15 * scales[at], 1.4826 * mad)
            unusual = max(unusual, abs(row[at] - center) / spread)

        return float(unusual)

    # Score known cars against their peers to calibrate the flag threshold.
    threshold = 3.25
    if len(rows) >= 25:
        reference = sorted(score(row, index) for index, row in enumerate(rows))
        threshold = max(threshold, reference[int(0.97 * (len(reference) - 1))])

    scores = [score(tuple(car[name] for name in _COLUMNS)) for car in test]
    return {"scores": scores, "flags": [value > threshold for value in scores]}
