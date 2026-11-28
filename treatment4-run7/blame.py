from math import comb, fsum

from guess import guess


def blame(train, car, direction):
    """Rank the input features that push this car's predicted MPG in the given direction."""
    if not train:
        return {"features": []}

    columns = ("Clndrs", "Volume", "Model", "origin")
    feature_count = len(columns)
    full_mask = (1 << feature_count) - 1

    # For each subset, keep this car's values for that subset and take
    # the remaining values together from each reference car.
    scenarios = {}
    subsets = []
    for mask in range(full_mask + 1):
        subset = []
        for reference in train:
            values = tuple(
                car[column] if mask & (1 << index) else reference[column]
                for index, column in enumerate(columns)
            )
            if values not in scenarios:
                scenarios[values] = len(scenarios)
            subset.append(scenarios[values])
        subsets.append(subset)

    # Predict all scenarios with one fitted model.
    predictions = guess(
        train, [dict(zip(columns, values)) for values in scenarios]
    )["mpg"]
    means = [
        fsum(predictions[index] for index in subset) / len(subset)
        for subset in subsets
    ]

    # Average each feature's marginal effect over all feature orderings.
    sign = 1 if direction == "good" else -1
    ranked = []
    for index, column in enumerate(columns):
        bit = 1 << index
        contribution = fsum(
            (means[mask | bit] - means[mask])
            / (feature_count * comb(feature_count - 1, mask.bit_count()))
            for mask in range(full_mask + 1)
            if not mask & bit
        )
        score = sign * contribution
        if score > 1e-12:
            ranked.append((column, score))

    ranked.sort(key=lambda item: -item[1])
    return {"features": [column for column, _ in ranked]}
