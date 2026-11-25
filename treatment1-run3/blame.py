from math import comb, exp, log1p


def blame(train, car, direction):
    """Rank input features by their contribution to the requested MPG direction."""
    columns = ("Volume", "Model", "Clndrs", "origin")
    rows = [row for row in train if row["car_id"] != car["car_id"]]
    if not rows:
        return {"features": []}

    volume = log1p(car["Volume"])
    observations = []
    for row in rows:
        distances = (
            ((log1p(row["Volume"]) - volume) / 0.30) ** 2,
            ((row["Model"] - car["Model"]) / 3.0) ** 2,
            ((row["Clndrs"] - car["Clndrs"]) / 1.5) ** 2,
            1.5 * (row["origin"] != car["origin"]),
        )
        observations.append((distances, row["Mpg+"]))

    # Estimate MPG among training cars that resemble the target on each subset.
    count = len(columns)
    estimates = []
    for mask in range(1 << count):
        included = [i for i in range(count) if mask & (1 << i)]
        distances = [
            sum(offsets[i] for i in included) for offsets, _ in observations
        ]
        nearest = min(distances)
        total_weight = weighted_mpg = 0.0
        for distance, (_, mpg) in zip(distances, observations):
            weight = exp(-0.5 * (distance - nearest))
            total_weight += weight
            weighted_mpg += weight * mpg
        estimates.append(weighted_mpg / total_weight)

    # Average each feature's incremental effect over all orders of adding it.
    sign = 1 if direction == "good" else -1
    scores = []
    for i in range(count):
        bit = 1 << i
        contribution = 0.0
        for mask in range(1 << count):
            if mask & bit:
                continue
            subset_size = bin(mask).count("1")
            contribution += (
                (estimates[mask | bit] - estimates[mask])
                / (count * comb(count - 1, subset_size))
            )
        scores.append(sign * contribution)

    ranked = sorted(range(count), key=lambda i: -scores[i])
    return {"features": [columns[i] for i in ranked if scores[i] > 1e-9]}
