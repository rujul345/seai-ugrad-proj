from math import comb, fsum

from guess import guess


def blame(train, car, direction):
    """Rank input features by their contribution to poor or good predicted MPG."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_count = len(features)
    full_mask = (1 << feature_count) - 1

    # Sample evenly across the training MPG distribution for the baseline.
    ordered = sorted(train, key=lambda row: (row["Mpg+"], row["car_id"]))
    sample_size = min(24, len(ordered))
    background = [
        ordered[(2 * i + 1) * len(ordered) // (2 * sample_size)]
        for i in range(sample_size)
    ]

    # For each subset, keep those values from the car and take the rest
    # from the same background row. Reuse predictions for identical inputs.
    prediction_inputs = {}
    subsets = []
    for mask in range(full_mask + 1):
        keys = []
        for row in background:
            key = tuple(
                (car if mask & (1 << index) else row)[feature]
                for index, feature in enumerate(features)
            )
            keys.append(key)
            if key not in prediction_inputs:
                candidate = dict(zip(features, key))
                candidate.update(car_id=car["car_id"], HpX=car["HpX"])
                prediction_inputs[key] = candidate
        subsets.append(keys)

    estimates = guess(train, list(prediction_inputs.values()))["mpg"]
    prediction_by_key = dict(zip(prediction_inputs, estimates))
    values = [
        fsum(prediction_by_key[key] for key in keys) / sample_size
        for keys in subsets
    ]

    # Average each feature's MPG change over all orders of adding features.
    weights = [
        1 / (feature_count * comb(feature_count - 1, size))
        for size in range(feature_count)
    ]
    sign = -1 if direction == "poor" else 1
    scores = []
    for index, feature in enumerate(features):
        bit = 1 << index
        contribution = fsum(
            weights[bin(mask).count("1")] * (values[mask | bit] - values[mask])
            for mask in range(full_mask + 1)
            if not mask & bit
        )
        score = sign * contribution
        if score > 1e-9:
            scores.append((feature, score))

    scores.sort(key=lambda item: item[1], reverse=True)
    return {"features": [feature for feature, _ in scores]}