from math import exp, fsum, log


def blame(train, car, direction):
    """Rank the inputs that push this car's predicted MPG in the given direction."""
    features = ("Clndrs", "Volume", "Model", "origin")
    neighbors = []
    volume = log(car["Volume"])

    for other in train:
        if other["car_id"] == car["car_id"]:
            continue
        distances = (
            0.75 * (car["Clndrs"] != other["Clndrs"]),
            ((volume - log(other["Volume"])) / 0.25) ** 2,
            ((car["Model"] - other["Model"]) / 3.0) ** 2,
            0.5 * (car["origin"] != other["origin"]),
        )
        neighbors.append((distances, other["Mpg+"]))

    if not neighbors:
        return {"features": []}

    # Predict MPG for each subset using the distances from its inputs alone.
    # With no inputs, every training car ties and the prediction is the mean.
    full_mask = (1 << len(features)) - 1
    predictions = []
    for mask in range(full_mask + 1):
        included = [index for index in range(len(features)) if mask & (1 << index)]
        ranked = sorted(
            (sum(distances[index] for index in included), mpg)
            for distances, mpg in neighbors
        )
        cutoff = ranked[min(11, len(ranked) - 1)][0]
        bandwidth = max(0.25, cutoff)
        weighted = [
            (exp(-2.0 * distance / bandwidth), mpg)
            for distance, mpg in ranked
            if distance <= cutoff
        ]
        predictions.append(
            fsum(weight * mpg for weight, mpg in weighted)
            / fsum(weight for weight, _ in weighted)
        )

    # Average each input's marginal effect over all 24 input orderings.
    order_counts = (6, 2, 2, 6)
    sign = -1 if direction == "poor" else 1
    ranked_features = []
    for index, name in enumerate(features):
        bit = 1 << index
        effect = fsum(
            order_counts[bin(mask).count("1")]
            * (predictions[mask | bit] - predictions[mask])
            for mask in range(full_mask + 1)
            if not mask & bit
        ) / 24
        contribution = sign * effect
        if contribution > 1e-9:
            ranked_features.append((contribution, name))

    ranked_features.sort(key=lambda item: (-item[0], item[1]))
    return {"features": [name for _, name in ranked_features]}
