def blame(train, car, direction):
    """Return the input features that support the requested MPG explanation."""
    features = ("Clndrs", "Volume", "Model", "origin")
    peers = [row for row in train if row["car_id"] != car["car_id"]]
    if not peers:
        return {"features": []}

    scales = {}
    for feature in features[:3]:
        values = [row[feature] for row in peers]
        scales[feature] = 0.2 * (max(values) - min(values)) or 1.0

    # Estimate MPG for each subset by giving more weight to similar cars.
    from math import exp

    subset_count = 1 << len(features)
    totals = [0.0] * subset_count
    weights = [0.0] * subset_count
    for row in peers:
        similarities = []
        for feature in features[:3]:
            distance = (row[feature] - car[feature]) / scales[feature]
            similarities.append(exp(-0.5 * distance * distance))
        similarities.append(1.0 if row["origin"] == car["origin"] else 0.05)

        subset_weights = [1.0]
        for similarity in similarities:
            subset_weights.extend(
                weight * similarity for weight in subset_weights[:]
            )
        for subset, weight in enumerate(subset_weights):
            totals[subset] += weight * row["Mpg+"]
            weights[subset] += weight

    baseline = totals[0] / weights[0]
    estimates = [
        total / weight if weight else baseline
        for total, weight in zip(totals, weights)
    ]

    # Average each feature's effect over every order of adding the features.
    size_weights = (0.25, 1.0 / 12.0, 1.0 / 12.0, 0.25)
    sign = -1 if direction == "poor" else 1
    scores = {}
    for index, feature in enumerate(features):
        bit = 1 << index
        contribution = 0.0
        for subset in range(subset_count):
            if not subset & bit:
                size = bin(subset).count("1")
                contribution += size_weights[size] * (
                    estimates[subset | bit] - estimates[subset]
                )
        scores[feature] = sign * contribution

    ranked = sorted(features, key=scores.__getitem__, reverse=True)
    return {"features": [feature for feature in ranked if scores[feature] > 1e-9]}