from math import comb, fsum

import ezr


def blame(train, car, direction):
    """Rank the car's features by their contribution to low or high MPG."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_weights = (0.6, 2.0, 1.5, 0.15)
    names = [*features, "Mpg+"]
    table = ezr.Tbl([names] + [[row[name] for name in names] for row in train])

    observed = [
        (col, car[col.txt], weight)
        for col, weight in zip(table.x, feature_weights)
        if car[col.txt] is not None
    ]
    count = len(observed)
    if not count:
        return {"features": []}

    # Cache each feature's part of the distance for every training row.
    distances = [
        [weight * ezr.gap(col, value, row[col.at]) ** 2 for row in table.rows]
        for col, value, weight in observed
    ]
    mpg_values = [row[-1] for row in table.rows]
    predictions = [ezr.mid(table.y[0])]
    cutoff_index = min(11, len(mpg_values) - 1)

    for mask in range(1, 1 << count):
        subset = [gaps for i, gaps in enumerate(distances) if mask & (1 << i)]
        squared_distances = [fsum(parts) for parts in zip(*subset)]
        cutoff = sorted(squared_distances)[cutoff_index]
        neighbors = [
            (mpg, 1.0 / (0.025 + distance))
            for mpg, distance in zip(mpg_values, squared_distances)
            if distance <= cutoff
        ]
        predictions.append(
            fsum(mpg * weight for mpg, weight in neighbors)
            / fsum(weight for _, weight in neighbors)
        )

    # Average each feature's marginal MPG effect over all feature orderings.
    sign = -1 if direction == "poor" else 1
    ranked = []
    for i, (col, _, _) in enumerate(observed):
        bit = 1 << i
        effect = sign * fsum(
            (predictions[mask | bit] - predictions[mask])
            / (count * comb(count - 1, mask.bit_count()))
            for mask in range(1 << count)
            if not mask & bit
        )
        if effect > 1e-9:
            ranked.append((effect, col.txt))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return {"features": [name for _, name in ranked]}
