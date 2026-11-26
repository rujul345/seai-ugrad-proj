from heapq import nsmallest
from math import isfinite

import ezr


def spot(train, test):
    """Score unusual measurements and MPG claims against comparable cars."""
    if not test:
        return {"scores": [], "flags": []}

    names = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
    weights = (0.75, 2.0, 1.25, 0.25, 2.0, 0.5)
    mpg_index = len(names) - 1

    def measurements(car):
        return tuple(
            value if value is not None and isfinite(value) else None
            for value in (car.get(name) for name in names)
        )

    reference = [(car["car_id"], measurements(car)) for car in train]
    scales = []
    bounds = []
    for index, name in enumerate(names):
        values = [row[index] for _, row in reference if row[index] is not None]
        if name == "origin" or not values:
            scales.append(1.0)
            bounds.append(None)
        else:
            column = ezr.adds(values, ezr.Num(name))
            scales.append(max(1.0, ezr.div(column)))
            bounds.append((min(values), max(values)))

    def score(car_id, values):
        evidence = 0.0
        for index, value in enumerate(values):
            if value is None or value <= 0:
                evidence = max(evidence, 8.0)
                continue
            if index == 3 and value not in (1, 2, 3):
                evidence = max(evidence, 8.0)
            if index in (0, 2) and value != int(value):
                evidence = max(evidence, 6.0)
            if bounds[index] is not None:
                low, high = bounds[index]
                excess = max(low - value, value - high, 0.0)
                if excess:
                    evidence = max(evidence, 1.5 + 4.0 * excess / scales[index])

        comparisons = []
        for other_id, other in reference:
            if other_id == car_id:
                continue
            gaps = tuple(
                weight * (
                    1.0 if value is None or peer is None
                    else float(value != peer) if index == 3
                    else ((value - peer) / scales[index]) ** 2
                )
                for index, (value, peer, weight) in enumerate(
                    zip(values, other, weights)
                )
            )
            comparisons.append((sum(gaps), gaps, other_id, other))

        for index, value in enumerate(values):
            if index == 3 or value is None:
                continue

            # Match on the other measurements so a typo cannot select its own peers.
            neighbors = nsmallest(
                12,
                (
                    (
                        max(0.0, total - gaps[index]) if index != mpg_index else total,
                        other_id,
                        other[index],
                    )
                    for total, gaps, other_id, other in comparisons
                    if other[index] is not None
                ),
            )
            if not neighbors:
                continue

            weighted = [
                (peer, 1.0 / (0.10 + distance))
                for distance, _, peer in neighbors
            ]
            total_weight = sum(weight for _, weight in weighted)
            expected = sum(peer * weight for peer, weight in weighted) / total_weight
            variance = sum(
                weight * (peer - expected) ** 2 for peer, weight in weighted
            ) / total_weight
            spread = max(0.30 * scales[index], variance ** 0.5)
            residual = abs(value - expected) / spread
            if index == mpg_index and value > expected:
                residual *= 1.2
            evidence = max(evidence, residual)

        return float(evidence)

    # Estimate the high end of ordinary scores without comparing a car to itself.
    threshold = 3.25
    if len(reference) >= 20:
        calibration = sorted(score(car_id, values) for car_id, values in reference)
        threshold = min(5.0, max(threshold, calibration[int(0.95 * len(calibration))]))

    scores = [score(car["car_id"], measurements(car)) for car in test]
    return {"scores": scores, "flags": [value > threshold for value in scores]}
