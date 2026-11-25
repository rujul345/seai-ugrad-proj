from math import exp, factorial, log


def blame(train, car, direction):
    """Rank the input features associated with this car's MPG direction."""
    names = ("Clndrs", "Volume", "Model", "origin")
    samples = [
        (row, float(row["Mpg+"]))
        for row in train
        if row["car_id"] != car["car_id"]
    ]
    if not samples:
        return {"features": []}

    # Compare the car with training examples using only the features in
    # each subset. Treat origin as categorical and volume on a log scale.
    subset_count = 1 << len(names)
    distances = []
    for row, mpg in samples:
        offsets = (
            ((row["Clndrs"] - car["Clndrs"]) / 2.5) ** 2,
            ((log(row["Volume"]) - log(car["Volume"])) / 0.45) ** 2,
            ((row["Model"] - car["Model"]) / 5.0) ** 2,
            0.65 ** 2 if row["origin"] != car["origin"] else 0.0,
        )
        subset_distances = [0.0] * subset_count
        for mask in range(1, subset_count):
            bit = mask & -mask
            subset_distances[mask] = (
                subset_distances[mask ^ bit] + offsets[bit.bit_length() - 1]
            )
        distances.append((subset_distances, mpg))

    estimates = []
    for mask in range(subset_count):
        nearest = min(values[mask] for values, _ in distances)
        total_weight = 0.0
        weighted_mpg = 0.0
        for values, mpg in distances:
            weight = exp(-2.0 * (values[mask] - nearest))
            total_weight += weight
            weighted_mpg += weight * mpg
        estimates.append(weighted_mpg / total_weight)

    # Average each feature's MPG contribution over all orders in which
    # the features could be revealed, sharing credit for correlated inputs.
    size = len(names)
    weights = [
        factorial(count) * factorial(size - count - 1) / factorial(size)
        for count in range(size)
    ]
    sign = -1 if direction == "poor" else 1
    scores = []
    for index, name in enumerate(names):
        bit = 1 << index
        contribution = sum(
            weights[bin(mask).count("1")]
            * (estimates[mask | bit] - estimates[mask])
            for mask in range(subset_count)
            if not mask & bit
        )
        scores.append((sign * contribution, name))

    scores.sort(key=lambda item: item[0], reverse=True)
    return {"features": [name for score, name in scores if score > 1e-9]}
