from math import exp, fsum, log


def blame(train, car, direction):
    """Rank the input features that push estimated MPG in the given direction."""
    features = ("Clndrs", "Volume", "Model", "origin")
    full_mask = (1 << len(features)) - 1
    cylinders = car["Clndrs"]
    log_volume = log(car["Volume"])
    year = car["Model"]
    origin = car["origin"]

    known = []
    for other in train:
        if other["car_id"] == car["car_id"]:
            continue
        distances = (
            ((cylinders - other["Clndrs"]) / 2.0) ** 2,
            ((log_volume - log(other["Volume"])) / 0.20) ** 2,
            ((year - other["Model"]) / 2.5) ** 2,
            0.75 if origin != other["origin"] else 0.0,
        )
        known.append((distances, other["Mpg+"]))

    if not known:
        return {"features": []}

    baseline = fsum(mpg for _, mpg in known) / len(known)
    predictions = [baseline]
    for mask in range(1, full_mask + 1):
        indices = [index for index in range(len(features)) if mask & (1 << index)]
        neighbors = sorted(
            (sum(distances[index] for index in indices), mpg)
            for distances, mpg in known
        )
        minimum = neighbors[0][0]
        cutoff = neighbors[min(12, len(neighbors)) - 1][0]
        bandwidth = max(1.0, cutoff - minimum)

        # Include all cars tied at the cutoff so a feature subset's estimate
        # does not depend on which of its equally close cars comes first.
        weights = []
        weighted_mpg = []
        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = exp(-2.0 * (distance - minimum) / bandwidth)
            weights.append(weight)
            weighted_mpg.append(weight * (mpg - baseline))
        predictions.append(baseline + fsum(weighted_mpg) / fsum(weights))

    # Average each feature's marginal MPG contribution over all orders in
    # which the four features could be added to the prediction.
    subset_weights = (1 / 4, 1 / 12, 1 / 12, 1 / 4)
    sign = -1 if direction == "poor" else 1
    ranked = []
    for index, feature in enumerate(features):
        bit = 1 << index
        contribution = fsum(
            subset_weights[bin(mask).count("1")]
            * (predictions[mask | bit] - predictions[mask])
            for mask in range(full_mask)
            if not mask & bit
        )
        score = sign * contribution
        if score > 1e-9:
            ranked.append((score, feature))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return {"features": [feature for _, feature in ranked]}
