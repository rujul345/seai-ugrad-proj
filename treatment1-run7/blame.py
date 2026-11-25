from math import exp, factorial, log


def blame(train, car, direction):
    """Rank the car's input features by their contribution to its MPG."""
    names = ("Clndrs", "Volume", "Model", "origin")
    examples = [row for row in train if row["car_id"] != car["car_id"]]
    if not examples:
        return {"features": []}

    size = len(names)
    coalition_count = 1 << size
    log_volume = log(car["Volume"])
    observations = [
        (
            (
                ((row["Clndrs"] - car["Clndrs"]) / 2.0) ** 2,
                ((log(row["Volume"]) - log_volume) / 0.25) ** 2,
                ((row["Model"] - car["Model"]) / 3.0) ** 2,
                0.35 * (row["origin"] != car["origin"]),
            ),
            row["Mpg+"],
        )
        for row in examples
    ]

    # Estimate MPG using similarity on just the features in each subset.
    estimates = []
    for subset in range(coalition_count):
        columns = [i for i in range(size) if subset & (1 << i)]
        distances = [
            sum(components[i] for i in columns)
            for components, _ in observations
        ]
        nearest = min(distances)
        weights = [exp(-2.0 * (distance - nearest)) for distance in distances]
        estimates.append(
            sum(weight * mpg for weight, (_, mpg) in zip(weights, observations))
            / sum(weights)
        )

    # Average each feature's MPG effect over all possible orders of adding it.
    order_weights = [
        factorial(count) * factorial(size - count - 1) / factorial(size)
        for count in range(size)
    ]
    sign = -1 if direction == "poor" else 1
    ranked = []
    for i, name in enumerate(names):
        bit = 1 << i
        contribution = 0.0
        for subset in range(coalition_count):
            if not subset & bit:
                count = bin(subset).count("1")
                contribution += order_weights[count] * (
                    estimates[subset | bit] - estimates[subset]
                )
        score = sign * contribution
        if score > 1e-9:
            ranked.append((name, score))

    ranked.sort(key=lambda item: -item[1])
    return {"features": [name for name, _ in ranked]}
