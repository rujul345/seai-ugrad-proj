from math import factorial, fsum

from guess import guess


def blame(train, car, direction):
    """Rank input features by their contribution to low or high predicted MPG."""
    features = ("Clndrs", "Volume", "Model", "origin")
    reference = [row for row in train if row["car_id"] != car["car_id"]]
    if not reference:
        return {"features": []}

    feature_count = len(features)
    full_mask = (1 << feature_count) - 1
    observed = tuple(car[feature] for feature in features)
    background = [
        tuple(row[feature] for feature in features) for row in reference
    ]

    # For each subset, hold those features at the car's values and average
    # predicted MPG over the remaining features from the reference cars.
    hybrids = {}
    subsets = []
    for mask in range(full_mask + 1):
        fixed = tuple(bool(mask & (1 << i)) for i in range(feature_count))
        rows = [
            tuple(value if keep else baseline for keep, value, baseline
                  in zip(fixed, observed, row))
            for row in background
        ]
        subsets.append(rows)
        hybrids.update(dict.fromkeys(rows))

    predictions = guess(
        reference, [dict(zip(features, row)) for row in hybrids]
    )["mpg"]
    mpg_by_row = dict(zip(hybrids, predictions))
    averages = [
        fsum(mpg_by_row[row] for row in rows) / len(rows) for rows in subsets
    ]

    # Shapley weights average each feature's impact over all feature orders.
    weights = [
        factorial(size) * factorial(feature_count - size - 1)
        / factorial(feature_count)
        for size in range(feature_count)
    ]
    subset_sizes = [bin(mask).count("1") for mask in range(full_mask + 1)]
    sign = -1 if direction == "poor" else 1
    ranked = []
    for index, feature in enumerate(features):
        bit = 1 << index
        contribution = sign * fsum(
            weights[subset_sizes[mask]] * (averages[mask | bit] - averages[mask])
            for mask in range(full_mask + 1)
            if not mask & bit
        )
        if contribution > 1e-9:
            ranked.append((feature, contribution))

    ranked.sort(key=lambda item: item[1], reverse=True)
    return {"features": [feature for feature, _ in ranked]}
