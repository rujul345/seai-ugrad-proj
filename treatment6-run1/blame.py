from math import comb, fsum

from guess import guess


def blame(train, car, direction):
    """Rank the inputs that push this car's predicted MPG in the given direction."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    count = len(features)
    full_mask = (1 << count) - 1

    # Use real feature combinations from evenly spaced MPG strata as references.
    ordered = sorted(train, key=lambda row: (row["Mpg+"], row["car_id"]))
    strata = min(16, len(ordered))
    references = [
        ordered[(2 * index + 1) * len(ordered) // (2 * strata)]
        for index in range(strata)
    ]
    target = tuple(car[name] for name in features)

    # Each mask keeps a subset of the car's inputs and fills the rest from
    # one reference car. Reuse predictions for repeated feature combinations.
    combinations = []
    for mask in range(full_mask + 1):
        combinations.append([
            tuple(
                target[index] if mask & (1 << index) else reference[name]
                for index, name in enumerate(features)
            )
            for reference in references
        ])

    unique = dict.fromkeys(values for group in combinations for values in group)
    predictions = guess(train, [dict(zip(features, values)) for values in unique])
    mpg_by_values = dict(zip(unique, predictions["mpg"]))
    averages = [
        fsum(mpg_by_values[values] for values in group) / strata
        for group in combinations
    ]

    # Shapley weights average each input's MPG contribution over all orders
    # in which the inputs could be added.
    sign = 1 if direction == "good" else -1
    scores = {}
    for index, name in enumerate(features):
        bit = 1 << index
        scores[name] = sign * fsum(
            (averages[mask | bit] - averages[mask])
            / (count * comb(count - 1, mask.bit_count()))
            for mask in range(full_mask + 1)
            if not mask & bit
        )

    return {
        "features": sorted(
            (name for name in features if scores[name] > 1e-9),
            key=scores.__getitem__,
            reverse=True,
        )
    }
