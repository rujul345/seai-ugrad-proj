from math import comb, fsum

from guess import guess


_INPUTS = ("Clndrs", "Volume", "Model", "origin")


def blame(train, car, direction):
    """Rank the input features that push this car's predicted MPG in the given direction."""
    if not train:
        return {"features": []}

    feature_count = len(_INPUTS)
    coalition_count = 1 << feature_count
    background_size = len(train)
    hybrids = []

    # Keep the car's values for features in the coalition and draw all
    # remaining values together from each background car.
    for mask in range(coalition_count):
        fixed = {
            name: car[name]
            for index, name in enumerate(_INPUTS)
            if mask & (1 << index)
        }
        for background in train:
            hybrid = {name: background[name] for name in _INPUTS}
            hybrid.update(fixed)
            hybrids.append(hybrid)

    predictions = guess(train, hybrids)["mpg"]
    coalition_means = [
        fsum(predictions[start : start + background_size]) / background_size
        for start in range(0, len(predictions), background_size)
    ]

    sign = -1 if direction == "poor" else 1
    contributions = []
    for index, name in enumerate(_INPUTS):
        bit = 1 << index
        # Average the marginal MPG change over every feature ordering.
        contribution = fsum(
            (coalition_means[mask | bit] - coalition_means[mask])
            / (feature_count * comb(feature_count - 1, mask.bit_count()))
            for mask in range(coalition_count)
            if not mask & bit
        )
        score = sign * contribution
        if score > 1e-9:
            contributions.append((name, score))

    contributions.sort(key=lambda entry: entry[1], reverse=True)
    return {"features": [name for name, _ in contributions]}
