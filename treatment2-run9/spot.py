from math import isfinite
from statistics import median

from guess import guess


def spot(train, test):
    """train: cars, all columns known. test: cars with all columns present,
    some of which may hold corrupted values (typos) or suspicious Mpg
    claims. Return {"scores": [...], "flags": [...]}: one float per test
    car (higher = more suspicious) and one bool per test car (True =
    suspicious), both in the same order as test."""
    if not test:
        return {"scores": [], "flags": []}

    numeric = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    discrete = ("Clndrs", "Model", "origin")
    measurements = ("Volume", "Lbs-", "Acc+", "Mpg+")
    rows = [
        tuple(car[name] for name in (*numeric, "origin"))
        for car in train
    ]

    def percentile(values, fraction):
        ordered = sorted(values)
        position = fraction * (len(ordered) - 1)
        index = int(position)
        remainder = position - index
        return ordered[index] + remainder * (
            ordered[min(index + 1, len(ordered) - 1)] - ordered[index]
        )

    domains = {name: {car[name] for car in train} for name in discrete}
    bounds = [(min(column), max(column)) for column in zip(*rows)] if rows else []
    spans = [high - low for low, high in bounds]
    targets = [numeric.index(name) for name in measurements]

    def local_errors(row, exclude=None):
        errors = []
        for target in targets:
            neighbors = []
            for index, known in enumerate(rows):
                if index == exclude:
                    continue
                distance = sum(
                    ((row[i] - known[i]) / span) ** 2
                    for i, span in enumerate(spans[:len(numeric)])
                    if i != target and span
                )
                distance += 0.08 * (row[-1] != known[-1])
                neighbors.append((distance, known[target]))

            neighbors.sort(key=lambda item: item[0])
            cutoff = neighbors[min(12, len(neighbors)) - 1][0]
            values = [value for distance, value in neighbors if distance <= cutoff]
            center = median(values)
            spread = median(abs(value - center) for value in values)
            scale = max(1.4826 * spread, 0.04 * spans[target], 0.5)
            errors.append(abs(row[target] - center) / scale)
        return errors

    local_limits = []
    mpg_limit = 0.0
    if len(train) >= 2:
        calibration = [local_errors(row, index) for index, row in enumerate(rows)]
        local_limits = [
            max(3.5, 1.15 * percentile(errors, 0.98))
            for errors in zip(*calibration)
        ]

        # Leave each car out when estimating the expected prediction error.
        mpg_errors = []
        for index, car in enumerate(train):
            peers = train[:index] + train[index + 1:]
            estimate = guess(peers, [car])["mpg"][0]
            mpg_errors.append(abs(car["Mpg+"] - estimate))
        mpg_limit = max(5.0, 1.15 * percentile(mpg_errors, 0.97))

    scores = []
    for car in test:
        row = tuple(car.get(name) for name in (*numeric, "origin"))
        if any(value is None or not isfinite(value) for value in row[:-1]):
            scores.append(10.0)
            continue

        score = 0.0
        for name in discrete:
            value = car.get(name)
            if value is None or (domains[name] and value not in domains[name]):
                score = 2.0

        for value, (low, high), span in zip(row, bounds, spans):
            excess = max(low - value, value - high, 0.0)
            score = max(score, excess / max(0.05 * span, 0.5))

        if local_limits:
            score = max(
                score,
                max(error / limit for error, limit in zip(local_errors(row), local_limits)),
            )

            # The feature-only estimate also checks MPG independently of the goals.
            estimate = guess(train, [car])["mpg"][0]
            score = max(score, abs(car["Mpg+"] - estimate) / mpg_limit)

        scores.append(float(score))

    return {"scores": scores, "flags": [score > 1.0 for score in scores]}
