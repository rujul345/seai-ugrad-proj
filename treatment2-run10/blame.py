from math import comb

from guess import guess


def blame(train, car, direction):
    """Rank input features that push predicted MPG in the requested direction."""
    features = ("Volume", "Model", "Clndrs", "origin")
    reference = [example for example in train if example["car_id"] != car["car_id"]]
    if not reference:
        return {"features": []}

    feature_count = len(features)
    queries = [
        {
            feature: car[feature] if mask & (1 << index) else None
            for index, feature in enumerate(features)
        }
        for mask in range(1 << feature_count)
    ]
    predictions = guess(reference, queries)["mpg"]
    sign = -1 if direction == "poor" else 1
    scores = {}

    # Average each feature's effect over every possible order of adding features.
    for index, feature in enumerate(features):
        bit = 1 << index
        contribution = 0.0
        for mask, prediction in enumerate(predictions):
            if mask & bit:
                continue
            subset_size = bin(mask).count("1")
            weight = 1 / (feature_count * comb(feature_count - 1, subset_size))
            contribution += weight * (predictions[mask | bit] - prediction)
        scores[feature] = sign * contribution

    ranked = sorted(features, key=scores.__getitem__, reverse=True)
    return {"features": [feature for feature in ranked if scores[feature] > 1e-9]}
