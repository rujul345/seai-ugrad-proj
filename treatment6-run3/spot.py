from math import isfinite
from statistics import median

import ezr
from guess import guess


def spot(train, test):
    """Score unusual measurements and MPG claims in test order."""
    features = ("Clndrs", "Volume", "Model", "origin")
    measurements = ("Volume", "Lbs-", "Acc+", "Mpg+")
    columns = features + ("Lbs-", "Acc+", "Mpg+")
    threshold = 3.0

    def known(value):
        return value is not None and isfinite(value)

    def valid(name, value):
        if not known(value):
            return False
        if name == "origin":
            return value in (1, 2, 3)
        if name == "Clndrs":
            return value in (3, 4, 5, 6, 8)
        if name == "Model":
            return value == int(value) and 70 <= value <= 82
        return value > 0

    if not test:
        return {"scores": [], "flags": []}

    # Each measurement is compared with peers selected without that measurement.
    # Floors keep repeated or coarsely rounded values from inflating the score.
    comparisons = {
        "Volume": (10.0, {"Clndrs": 2, "Lbs-": 2, "Model": 0.25, "origin": 0.25}),
        "Lbs-": (125.0, {"Clndrs": 1, "Volume": 3, "Model": 0.5, "origin": 0.25}),
        "Acc+": (1.4, {"Clndrs": 1, "Volume": 2, "Lbs-": 1, "Model": 0.25}),
        "Mpg+": (2.5, {"Clndrs": 1, "Volume": 2, "Lbs-": 2, "Model": 1, "origin": 0.25}),
    }

    # Use the training spreads for neighbor distances and keep raw distances
    # between numeric values so values beyond the training range stay distinct.
    scales = {
        name: max(1.0, ezr.div(ezr.adds(row[name] for row in train)))
        for name in ("Volume", "Model", "Lbs-")
    }
    ranges = {}
    if train:
        for name in measurements:
            values = [row[name] for row in train]
            ranges[name] = min(values), max(values), ezr.div(ezr.adds(values))

    queries = [
        {name: car[name] if valid(name, car[name]) else None for name in features}
        for car in test
    ]
    predicted_mpg = guess(train, queries)["mpg"]

    scores = []
    for car, prediction in zip(test, predicted_mpg):
        invalid = {name for name in columns if not valid(name, car[name])}
        score = 6.0 if invalid else 0.0
        for name, (floor, weights) in comparisons.items():
            value = car[name]
            if not train or not known(value):
                continue

            low, high, spread = ranges[name]
            excess = max(low - value, value - high, 0.0)
            score = max(score, excess / max(floor, spread / 3))

            inputs = [(key, weight) for key, weight in weights.items() if key not in invalid]
            if not inputs:
                continue

            def distance(row):
                return sum(
                    weight * (
                        ((car[key] - row[key]) / scales[key]) ** 2
                        if key in scales else float(car[key] != row[key])
                    )
                    for key, weight in inputs
                )

            neighbors = sorted((distance(row), row[name]) for row in train)
            cutoff = neighbors[min(11, len(neighbors) - 1)][0]
            nearby = [measurement for gap, measurement in neighbors if gap <= cutoff]
            center = median(nearby)
            deviation = median(abs(measurement - center) for measurement in nearby)
            scale = max(floor, 1.4826 * deviation)

            if name == "Mpg+" and not invalid.intersection(features):
                # The feature-only estimate supplies a second reference when
                # the recorded weight and the other inputs disagree.
                center = 0.75 * center + 0.25 * prediction
            score = max(score, abs(value - center) / scale)

        scores.append(float(score))

    return {"scores": scores, "flags": [score >= threshold for score in scores]}
