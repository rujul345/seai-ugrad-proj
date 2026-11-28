from math import comb

import ezr


def blame(train, car, direction):
    """Rank the car's features by their contribution to poor or good MPG."""
    features = ("Clndrs", "Volume", "Model", "origin")
    examples = [example for example in train if example["car_id"] != car["car_id"]]
    if not examples:
        return {"features": []}

    count = len(features)
    mpg_index = count
    rows = [[example[name] for name in features] + [example["Mpg+"]]
            for example in examples]
    table = ezr.Tbl([[*features, "Mpg+"], *rows])
    values = [car[name] for name in features]
    gaps = [
        [ezr.gap(col, values[col.at], row[col.at]) ** 2 for col in table.x]
        for row in table.rows
    ]

    # Predict MPG from each subset of the car's features. With no features,
    # every training car is equally relevant, so use the training mean.
    predictions = [sum(row[mpg_index] for row in rows) / len(rows)]
    for mask in range(1, 1 << count):
        indices = [i for i in range(count) if mask & (1 << i)]
        neighbors = sorted(
            (sum(row_gaps[i] for i in indices) / len(indices), row[mpg_index])
            for row_gaps, row in zip(gaps, rows)
        )
        cutoff = neighbors[min(8, len(neighbors) - 1)][0]
        weighted_mpg = total_weight = 0.0
        for distance_squared, mpg in neighbors:
            if distance_squared > cutoff:
                break
            weight = 1.0 / (distance_squared + 0.0025)
            weighted_mpg += weight * mpg
            total_weight += weight
        predictions.append(weighted_mpg / total_weight)

    # Average each feature's marginal effect over all possible feature orders.
    sign = 1 if direction == "good" else -1
    contributions = {}
    for i, name in enumerate(features):
        bit = 1 << i
        effect = sum(
            (predictions[mask | bit] - predictions[mask])
            / (count * comb(count - 1, mask.bit_count()))
            for mask in range(1 << count)
            if not mask & bit
        )
        contributions[name] = sign * effect

    ranked = sorted(features, key=contributions.__getitem__, reverse=True)
    return {"features": [name for name in ranked if contributions[name] > 1e-9]}
