from math import isfinite
from statistics import median

import ezr


def spot(train, test):
    """Score unusual measurements and fuel-efficiency claims in test order."""
    columns = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+", "origin")
    numeric = columns[:-1]
    if not test:
        return {"scores": [], "flags": []}

    def valid(index, value):
        if value is None or not isfinite(value):
            return False
        if index == 0:
            return value > 0 and value == int(value)
        if index == 2:
            return 70 <= value <= 82 and value == int(value)
        if index == 6:
            return value in (1, 2, 3)
        return value > 0

    if not train:
        flags = [
            any(not valid(i, car.get(name)) for i, name in enumerate(columns))
            for car in test
        ]
        return {"scores": [float(flag) for flag in flags], "flags": flags}

    rows = [tuple(car[name] for name in columns) for car in train]
    values = list(zip(*rows))
    scales = [
        max(ezr.div(ezr.adds(values[i])), minimum)
        for i, minimum in enumerate((1.0, 10.0, 1.0, 100.0, 0.5, 2.0))
    ]
    bounds = [(min(column), max(column)) for column in values[:-1]]
    # Engine size and weight are especially informative about expected MPG.
    weights = (0.6, 1.4, 0.8, 1.5, 0.5, 0.8, 0.25)

    def signals(row, reference):
        usable = [valid(i, value) for i, value in enumerate(row)]
        neighbors = [[] for _ in numeric]
        for example in reference:
            gaps = [
                weights[i] * ((row[i] - example[i]) / scales[i]) ** 2
                if usable[i] else 0.0
                for i in range(len(numeric))
            ]
            origin_gap = weights[-1] * (usable[-1] and row[-1] != example[-1])
            distance = sum(gaps) + origin_gap
            for i, gap in enumerate(gaps):
                neighbors[i].append((max(0.0, distance - gap), example[i]))

        result = []
        for i, candidates in enumerate(neighbors):
            if not usable[i]:
                result.append(0.0)
                continue
            lo, hi = bounds[i]
            value = row[i]
            outside = max(lo - value, value - hi, 0.0) / scales[i]
            residual = 0.0
            if candidates:
                candidates.sort(key=lambda item: item[0])
                cutoff = candidates[min(11, len(candidates) - 1)][0]
                nearby = [
                    measurement for distance, measurement in candidates
                    if distance <= cutoff + 1e-12
                ]
                center = median(nearby)
                spread = 1.4826 * median(abs(x - center) for x in nearby)
                residual = abs(value - center) / max(spread, 0.25 * scales[i])
            result.append(max(residual, 3.0 * outside))
        return result

    def quantile(items, fraction):
        ordered = sorted(items)
        return ordered[int(fraction * (len(ordered) - 1))]

    # Score training cars against their peers so a car cannot explain itself.
    calibration = [
        signals(row, rows[:i] + rows[i + 1:])
        for i, row in enumerate(rows)
    ]
    baselines = [
        max(1.0, quantile(column, 0.90)) for column in zip(*calibration)
    ]

    def combined(evidence):
        return max(value / baseline for value, baseline in zip(evidence, baselines))

    threshold = max(1.6, quantile([combined(row) for row in calibration], 0.97))
    scores = []
    flags = []
    for car in test:
        row = tuple(car.get(name) for name in columns)
        score = combined(signals(row, rows))
        if any(not valid(i, value) for i, value in enumerate(row)):
            score = max(score, 2.0 * threshold)
        scores.append(float(score))
        flags.append(score > threshold)

    return {"scores": scores, "flags": flags}
