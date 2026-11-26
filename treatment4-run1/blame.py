from math import comb, fsum

from guess import guess

_FEATURES = ("Clndrs", "Volume", "Model", "origin")


def blame(train, car, direction):
    """Rank the car's features by their contribution to poor or good MPG."""
    if not train:
        return {"features": []}

    count = len(_FEATURES)
    full_mask = (1 << count) - 1

    # For each subset, keep the car's values for features in that subset
    # and take all remaining values together from each training car.
    hybrids = []
    for mask in range(full_mask):
        for reference in train:
            hybrids.append({
                name: (car if mask & (1 << index) else reference)[name]
                for index, name in enumerate(_FEATURES)
            })
    hybrids.append({name: car[name] for name in _FEATURES})

    predictions = guess(train, hybrids)["mpg"]
    size = len(train)
    averages = [
        fsum(predictions[start:start + size]) / size
        for start in range(0, full_mask * size, size)
    ]
    averages.append(predictions[-1])

    # Average each feature's marginal effect across all feature orderings.
    weights = [1 / (count * comb(count - 1, k)) for k in range(count)]
    sign = -1 if direction == "poor" else 1
    scores = {}
    for index, name in enumerate(_FEATURES):
        bit = 1 << index
        scores[name] = sign * fsum(
            weights[mask.bit_count()] * (averages[mask | bit] - averages[mask])
            for mask in range(full_mask)
            if not mask & bit
        )

    ranked = sorted(_FEATURES, key=scores.__getitem__, reverse=True)
    return {"features": [name for name in ranked if scores[name] > 1e-12]}
