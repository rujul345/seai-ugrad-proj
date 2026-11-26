from math import comb

import ezr


def blame(train, car, direction):
    """Rank input features by how much they support the requested MPG direction."""
    names = ("Volume", "Model", "Clndrs", "origin")
    rows = [row for row in train if row["car_id"] != car["car_id"]]
    if not rows:
        return {"features": []}

    columns = [
        ezr.adds((row[name] for row in rows), ezr.Num(name))
        for name in names[:3]
    ]
    target = [ezr.norm(col, car[col.txt]) for col in columns]
    examples = []
    for row in rows:
        gaps = tuple(
            weight * (value - ezr.norm(col, row[col.txt])) ** 2
            for col, value, weight in zip(columns, target, (2.0, 1.0, 0.5))
        ) + (0.04 * (car["origin"] != row["origin"]),)
        examples.append((gaps, row["car_id"], row["Mpg+"]))

    # Estimate MPG using each subset of the car's input features.
    size = len(names)
    estimates = {}
    for mask in range(1 << size):
        selected = [i for i in range(size) if mask & (1 << i)]
        if not selected:
            estimates[mask] = sum(mpg for _, _, mpg in examples) / len(examples)
            continue

        neighbors = sorted(
            (sum(gaps[i] for i in selected), car_id, mpg)
            for gaps, car_id, mpg in examples
        )
        total = weight_sum = 0.0
        for distance, _, mpg in neighbors[:12]:
            weight = 1.0 / (0.005 + distance)
            total += weight * mpg
            weight_sum += weight
        estimates[mask] = total / weight_sum

    # Average each feature's marginal effect over all feature orderings.
    sign = -1 if direction == "poor" else 1
    ranked = []
    for i, name in enumerate(names):
        bit = 1 << i
        contribution = sum(
            (estimate_with_feature - estimates[mask ^ bit])
            / (size * comb(size - 1, (mask ^ bit).bit_count()))
            for mask, estimate_with_feature in estimates.items()
            if mask & bit
        )
        score = sign * contribution
        if score > 1e-9:
            ranked.append((score, name))

    ranked.sort(key=lambda entry: (-entry[0], entry[1]))
    return {"features": [name for _, name in ranked]}
