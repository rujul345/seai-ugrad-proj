from math import comb, fsum

from guess import guess


def blame(train, car, direction):
    """Rank the inputs that push this car's predicted MPG in the given direction."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_count = len(features)
    full_mask = (1 << feature_count) - 1

    # For each subset, hold the car's selected inputs fixed and take the
    # remaining inputs together from each training car.
    examples = []
    bounds = []
    for mask in range(full_mask + 1):
        start = len(examples)
        fixed = {
            name: car[name]
            for index, name in enumerate(features)
            if mask & (1 << index)
        }
        background = (car,) if mask == full_mask else train
        for reference in background:
            example = {name: reference[name] for name in features}
            example.update(fixed)
            examples.append(example)
        bounds.append((start, len(examples)))

    predictions = guess(train, examples)["mpg"]
    means = [
        fsum(predictions[start:end]) / (end - start)
        for start, end in bounds
    ]

    # Average each input's marginal effect over all possible input orderings.
    direction_sign = -1 if direction == "poor" else 1
    ranked = []
    for index, name in enumerate(features):
        bit = 1 << index
        contribution = fsum(
            (means[mask | bit] - means[mask])
            / (feature_count * comb(feature_count - 1, bin(mask).count("1")))
            for mask in range(full_mask + 1)
            if not mask & bit
        )
        score = direction_sign * contribution
        if score > 1e-9:
            ranked.append((score, name))

    ranked.sort(key=lambda item: -item[0])
    return {"features": [name for _, name in ranked]}
