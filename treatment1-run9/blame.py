import math


def blame(train, car, direction):
    """Rank the input features that push this car's estimated MPG in direction."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_count = len(features)
    subset_count = 1 << feature_count

    # Scale numeric distances by the spread of each feature in training.
    scales = {}
    for name in features[:-1]:
        mean = math.fsum(row[name] for row in train) / len(train)
        variance = math.fsum((row[name] - mean) ** 2 for row in train) / len(train)
        scales[name] = 0.5 * math.sqrt(variance)

    totals = [0.0] * subset_count
    weights = [0.0] * subset_count
    baseline = math.fsum(row["Mpg+"] for row in train) / len(train)

    # Estimate MPG for each subset by weighting cars by how closely they
    # match the query on the features in that subset.
    for row in train:
        similarities = []
        for name in features:
            if name == "origin":
                similarity = 1.0 if row[name] == car[name] else 0.1
            elif scales[name] == 0:
                similarity = 1.0
            else:
                distance = abs(row[name] - car[name]) / scales[name]
                similarity = math.exp(-0.5 * min(distance, 12.0) ** 2)
            similarities.append(similarity)

        subset_weights = [1.0] * subset_count
        for mask in range(1, subset_count):
            bit = mask & -mask
            index = bit.bit_length() - 1
            weight = subset_weights[mask ^ bit] * similarities[index]
            subset_weights[mask] = weight
            weights[mask] += weight
            totals[mask] += weight * (row["Mpg+"] - baseline)

    estimates = [0.0] + [
        totals[mask] / weights[mask] for mask in range(1, subset_count)
    ]

    # Average each feature's marginal effect over all feature orderings.
    subset_factors = [
        1.0 / (feature_count * math.comb(feature_count - 1, size))
        for size in range(feature_count)
    ]
    sign = -1.0 if direction == "poor" else 1.0
    scores = []
    for index in range(feature_count):
        bit = 1 << index
        contribution = math.fsum(
            subset_factors[bin(mask).count("1")]
            * (estimates[mask | bit] - estimates[mask])
            for mask in range(subset_count)
            if not mask & bit
        )
        scores.append(sign * contribution)

    ranked = sorted(range(feature_count), key=lambda index: -scores[index])
    return {"features": [features[index] for index in ranked if scores[index] > 1e-9]}
