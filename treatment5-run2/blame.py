from math import comb

import ezr


def blame(train, car, direction):
    """Rank the car's features by their estimated contribution to MPG."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    weights = (0.5, 2.0, 1.5, 0.15)
    count = len(features)
    table = ezr.Tbl(
        [list(features) + ["Mpg+"]]
        + [[example[name] for name in features] + [example["Mpg+"]]
           for example in train]
    )
    distances = [
        tuple(
            weight * ezr.gap(column, car[column.txt], row[column.at]) ** 2
            for column, weight in zip(table.x, weights)
        )
        for row in table.rows
    ]

    # Estimate MPG using each feature subset. The empty subset gives the
    # training mean, and the full subset uses the same distance as guess.
    estimates = [sum(row[-1] for row in table.rows) / len(table.rows)]
    for subset in range(1, 1 << count):
        indices = [index for index in range(count) if subset & (1 << index)]
        neighbors = [
            (sum(gaps[index] for index in indices), row[-1])
            for gaps, row in zip(distances, table.rows)
        ]
        neighbors.sort(key=lambda neighbor: neighbor[0])
        cutoff = neighbors[min(8, len(neighbors) - 1)][0]

        weighted_mpg = total_weight = 0.0
        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (0.02 + distance)
            weighted_mpg += weight * mpg
            total_weight += weight
        estimates.append(weighted_mpg / total_weight)

    # Average each feature's marginal effect over all orders of inclusion.
    sign = -1 if direction == "poor" else 1
    ranked = []
    for index, name in enumerate(features):
        bit = 1 << index
        effect = sum(
            (estimates[subset | bit] - estimates[subset])
            / (count * comb(count - 1, subset.bit_count()))
            for subset in range(1 << count)
            if not subset & bit
        )
        score = sign * effect
        if score > 1e-9:
            ranked.append((name, score))

    ranked.sort(key=lambda item: -item[1])
    return {"features": [name for name, _ in ranked]}
