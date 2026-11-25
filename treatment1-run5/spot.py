from math import isfinite
from statistics import median


def spot(train, test):
    """Score unusual measurements and fuel economy claims in test order."""
    if not test:
        return {"scores": [], "flags": []}

    numeric = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    # Compare each measurement with peers selected without that measurement.
    # Weight and model year are particularly informative for fuel economy.
    predictors = {
        "Volume": (("Clndrs", 3), ("Lbs-", 2), ("origin", 1), ("Model", 1)),
        "Lbs-": (("Volume", 3), ("Clndrs", 2), ("Model", 1), ("origin", 1)),
        "Acc+": (("Volume", 3), ("Lbs-", 3), ("Clndrs", 1), ("Model", 1)),
        "Mpg+": (
            ("Lbs-", 4), ("Volume", 2), ("Model", 2),
            ("Clndrs", 1), ("origin", 1), ("Acc+", 1),
        ),
    }

    def valid_number(value):
        return value is not None and isfinite(value)

    def domain_score(car):
        score = 0.0
        if car["origin"] not in (1, 2, 3):
            score = 3.0
        for column in numeric:
            value = car[column]
            if not valid_number(value) or value <= 0:
                score = 3.0
            elif column == "Model" and (value % 1 or not 70 <= value <= 82):
                score = max(score, 2.0)
            elif column == "Clndrs" and value % 1:
                score = max(score, 2.0)
        return score

    bounds = {
        column: (min(row[column] for row in train), max(row[column] for row in train))
        for column in numeric
    } if train else {}
    spans = {column: high - low for column, (low, high) in bounds.items()}
    cylinder_counts = {row["Clndrs"] for row in train}

    def range_score(car):
        score = 0.0
        for column, (low, high) in bounds.items():
            value = car[column]
            if not valid_number(value):
                continue
            excess = max(low - value, value - high, 0)
            # Give held-out cars room to extend the observed range.
            margin = max(0.06 * spans[column], 0.05 * abs(low), 1.0)
            score = max(score, excess / margin)
        if cylinder_counts and car["Clndrs"] not in cylinder_counts:
            # An uncommon cylinder count is evidence even within the range.
            score = max(score, 0.85)
        return score

    def departure(car, target, excluded):
        value = car[target]
        if not valid_number(value):
            return 0.0

        peers = []
        for index, row in enumerate(train):
            if index == excluded:
                continue
            distance = 0.0
            for column, weight in predictors[target]:
                observed = car[column]
                if column == "origin":
                    gap = 0.35 * (observed != row[column])
                elif not valid_number(observed):
                    continue
                else:
                    gap = abs(observed - row[column]) / (spans[column] or 1.0)
                distance += weight * gap ** 2
            peers.append((distance, row[target]))

        if not peers:
            return 0.0

        peers.sort()
        cutoff = peers[min(11, len(peers) - 1)][0]
        values = [measurement for distance, measurement in peers if distance <= cutoff]
        center = median(values)
        spread = 1.4826 * median(abs(measurement - center) for measurement in values)
        # Repeated or rounded measurements can make the local spread zero.
        floor = max(0.05 * spans[target], 0.05 * abs(center), 1.0)
        return abs(value - center) / max(spread, floor)

    def percentile(values, fraction):
        ordered = sorted(values)
        return ordered[int(fraction * (len(ordered) - 1))]

    scales = {}
    threshold = 1.0
    if len(train) >= 8:
        reference = [
            {target: departure(row, target, index) for target in predictors}
            for index, row in enumerate(train)
        ]
        scales = {
            target: max(1.0, percentile([row[target] for row in reference], 0.90))
            for target in predictors
        }
        combined = [
            max(row[target] / scales[target] for target in predictors)
            for row in reference
        ]
        threshold = max(1.25, percentile(combined, 0.97))

    scores = []
    flags = []
    for car in test:
        score = max(domain_score(car), range_score(car))
        for target, scale in scales.items():
            score = max(score, departure(car, target, None) / (scale * threshold))
        scores.append(float(score))
        flags.append(score > 1.0)
    return {"scores": scores, "flags": flags}
