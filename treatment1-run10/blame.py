from math import exp, factorial, fsum, log


def blame(train, car, direction):
    """Rank input features that support the car's poor or good MPG."""
    if not train or direction not in ("poor", "good"):
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    count = len(features)
    full_mask = (1 << count) - 1

    examples = []
    for other in train:
        # Give closer numeric values and matching origins more weight.
        distances = (
            ((other["Clndrs"] - car["Clndrs"]) / 2.0) ** 2,
            ((log(other["Volume"]) - log(car["Volume"])) / 0.35) ** 2,
            ((other["Model"] - car["Model"]) / 4.0) ** 2,
            0.0 if other["origin"] == car["origin"] else 1.5,
        )
        examples.append((distances, other["Mpg+"]))

    # Estimate MPG for every subset of the car's input characteristics.
    estimates = []
    for mask in range(full_mask + 1):
        selected = [i for i in range(count) if mask & (1 << i)]
        distances = [
            sum(row[i] for i in selected) for row, _ in examples
        ]
        nearest = min(distances)
        weights = [exp(-0.5 * (distance - nearest)) for distance in distances]
        estimates.append(
            fsum(weight * mpg for weight, (_, mpg) in zip(weights, examples))
            / fsum(weights)
        )

    # Average each feature's marginal MPG change over all feature orders.
    order_weights = [
        factorial(size) * factorial(count - size - 1) / factorial(count)
        for size in range(count)
    ]
    sign = 1 if direction == "good" else -1
    ranked = []
    for i, feature in enumerate(features):
        bit = 1 << i
        contribution = fsum(
            order_weights[mask.bit_count()] * (estimates[mask | bit] - estimates[mask])
            for mask in range(full_mask + 1)
            if not mask & bit
        )
        score = sign * contribution
        if score > 1e-9:
            ranked.append((score, feature))

    ranked.sort(key=lambda item: -item[0])
    return {"features": [feature for _, feature in ranked]}
