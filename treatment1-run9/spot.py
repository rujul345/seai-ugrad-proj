from math import isfinite
from statistics import median


def spot(train, test):
    """Score unusual measurements and suspicious fuel-economy claims."""
    if not train or not test:
        return {
            "scores": [0.0 for _ in test],
            "flags": [False for _ in test],
        }

    columns = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    # Minimum spreads keep tightly clustered or rounded measurements from
    # turning small differences into large anomaly scores.
    minimum_spreads = (1.0, 10.0, 1.0, 100.0, 0.75, 2.5)
    mpg_index = len(columns) - 1
    rows = [tuple(car[name] for name in columns) for car in train]
    origins = [car["origin"] for car in train]
    known_origins = set(origins)

    def quantile(ordered, fraction):
        position = fraction * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (position - lower) * (
            ordered[upper] - ordered[lower]
        )

    bounds = []
    scales = []
    for values, minimum in zip(zip(*rows), minimum_spreads):
        ordered = sorted(values)
        bounds.append((ordered[0], ordered[-1]))
        scales.append(
            max(minimum, quantile(ordered, 0.9) - quantile(ordered, 0.1))
        )

    def residuals(row, origin, omit=None):
        # Compare each measurement with peers selected without using that
        # measurement. In particular, the MPG claim cannot choose its peers.
        neighbors = [[] for _ in columns]
        for index, reference in enumerate(rows):
            if index == omit:
                continue
            distances = [
                abs(value - expected) / scale if value is not None else 0.0
                for value, expected, scale in zip(row, reference, scales)
            ]
            # Cap each contribution so a single typo has limited influence
            # when finding peers for the other measurements.
            distances = [min(distance, 2.0) ** 2 for distance in distances]
            total = sum(distances) + 0.16 * (origin != origins[index])
            for target, distance in enumerate(distances):
                neighbors[target].append((total - distance, reference[target]))

        results = []
        for value, candidates, minimum in zip(row, neighbors, minimum_spreads):
            if value is None or not candidates:
                results.append(0.0)
                continue

            candidates.sort(key=lambda candidate: candidate[0])
            # Include ties at the neighborhood boundary.
            cutoff = candidates[min(14, len(candidates) - 1)][0]
            peer_values = [
                measurement
                for distance, measurement in candidates
                if distance <= cutoff
            ]
            center = median(peer_values)
            deviation = median(abs(peer - center) for peer in peer_values)
            results.append((value - center) / max(minimum, 1.4826 * deviation))
        return results

    # Leave each reference car out of its own neighborhood. Use the upper
    # tail of those scores to account for naturally unusual clean cars.
    reference_scores = [[] for _ in columns]
    high_mpg_scores = []
    for index, (row, origin) in enumerate(zip(rows, origins)):
        differences = residuals(row, origin, omit=index)
        for scores, difference in zip(reference_scores, differences):
            scores.append(abs(difference))
        high_mpg_scores.append(max(0.0, differences[mpg_index]))

    limits = [
        max(3.0, quantile(sorted(scores), 0.99))
        for scores in reference_scores
    ]
    high_mpg_limit = max(3.0, quantile(sorted(high_mpg_scores), 0.98))

    scores = []
    flags = []
    for car in test:
        values = tuple(car[name] for name in columns)
        row = tuple(
            value if value is not None and isfinite(value) else None
            for value in values
        )
        origin = car["origin"]
        score = 2.0 if origin not in known_origins else 0.0

        for index, value in enumerate(row):
            if value is None:
                score = max(score, 2.0)
                continue
            low, high = bounds[index]
            outside = max(0.0, low - value, value - high)
            score = max(score, outside / (0.15 * scales[index]))

        differences = residuals(row, origin)
        for difference, limit in zip(differences, limits):
            score = max(score, abs(difference) / limit)
        score = max(score, differences[mpg_index] / high_mpg_limit)

        scores.append(float(score))
        flags.append(score > 1.0)

    return {"scores": scores, "flags": flags}
