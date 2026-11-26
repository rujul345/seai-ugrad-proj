from itertools import combinations
from math import comb, fsum

from guess import guess


def blame(train, car, direction):
    """Rank the car's input features by their contribution to predicted MPG."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    subsets = [
        frozenset(subset)
        for size in range(len(features) + 1)
        for subset in combinations(features, size)
    ]

    # A missing feature is omitted from guess's neighbor distance.
    queries = [
        {name: car[name] if name in subset else None for name in features}
        for subset in subsets
    ]
    predictions = dict(zip(subsets, guess(train, queries)["mpg"]))

    sign = -1 if direction == "poor" else 1
    count = len(features)
    contributions = {}
    for name in features:
        # Average the change in MPG when this feature is revealed over
        # all possible orders in which the features can be revealed.
        contribution = fsum(
            (predictions[subset | {name}] - predictions[subset])
            / (count * comb(count - 1, len(subset)))
            for subset in subsets
            if name not in subset
        )
        score = sign * contribution
        if score > 1e-9:
            contributions[name] = score

    return {"features": sorted(contributions, key=contributions.get, reverse=True)}
