from math import comb, fsum

from guess import guess


def blame(train, car, direction):
    """Rank the input features that move predicted MPG in the given direction."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_count = len(features)
    full_mask = (1 << feature_count) - 1

    # For each subset, keep the target car's values for those features and
    # take the other values together from each training car.
    candidates = []
    for mask in range(full_mask):
        fixed = {
            name: car[name]
            for index, name in enumerate(features)
            if mask & (1 << index)
        }
        for reference in train:
            candidates.append({**reference, **fixed})
    candidates.append(car)

    # Predict every subset in one call so they all use the same fitted model.
    predictions = guess(train, candidates)["mpg"]
    size = len(train)
    subset_mpg = [
        fsum(predictions[start:start + size]) / size
        for start in range(0, full_mask * size, size)
    ]
    subset_mpg.append(predictions[-1])

    # Average each feature's marginal effect over all feature orderings.
    sign = -1 if direction == "poor" else 1
    scores = {}
    for index, name in enumerate(features):
        bit = 1 << index
        scores[name] = sign * fsum(
            (subset_mpg[mask | bit] - subset_mpg[mask])
            / (feature_count * comb(feature_count - 1, bin(mask).count("1")))
            for mask in range(full_mask)
            if not mask & bit
        )

    ranked = sorted(features, key=scores.__getitem__, reverse=True)
    return {"features": [name for name in ranked if scores[name] > 1e-9]}
