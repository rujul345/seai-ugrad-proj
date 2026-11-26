from itertools import combinations
from math import comb

from guess import guess


def blame(train, car, direction):
    """Return the input features that push predicted MPG in the given direction."""
    features = ("Clndrs", "Volume", "Model", "origin")
    known = tuple(name for name in features if car[name] is not None)
    reference = [row for row in train if row["car_id"] != car["car_id"]]
    if not reference or not known:
        return {"features": []}

    # Predict MPG for every subset using guess's missing-feature handling.
    subsets = [
        frozenset(subset)
        for size in range(len(known) + 1)
        for subset in combinations(known, size)
    ]
    queries = [
        {name: car[name] if name in subset else None for name in features}
        for subset in subsets
    ]
    predictions = dict(zip(subsets, guess(reference, queries)["mpg"]))

    # Average each feature's marginal effect over all orders of observation.
    count = len(known)
    sign = -1 if direction == "poor" else 1
    scores = {}
    for name in known:
        effect = sum(
            (predictions[subset | {name}] - predictions[subset])
            / (count * comb(count - 1, len(subset)))
            for subset in subsets
            if name not in subset
        )
        scores[name] = sign * effect

    return {
        "features": sorted(
            (name for name in known if scores[name] > 1e-9),
            key=scores.get,
            reverse=True,
        )
    }
