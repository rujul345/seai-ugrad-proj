from itertools import combinations
from math import comb, fsum

from guess import guess


def blame(train, car, direction):
    """Rank the input features that push this car's predicted MPG in direction."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_count = len(features)
    subsets = [
        subset
        for size in range(feature_count + 1)
        for subset in combinations(features, size)
    ]

    # For each subset, keep this car's values and fill the other inputs
    # from the same training car so those background values stay together.
    background = [{name: row[name] for name in features} for row in train]
    candidates = []
    slices = {}
    for subset in subsets:
        fixed = {name: car[name] for name in subset}
        start = len(candidates)
        rows = background if len(subset) < feature_count else background[:1]
        candidates.extend({**row, **fixed} for row in rows)
        slices[subset] = slice(start, len(candidates))

    predictions = guess(train, candidates)["mpg"]
    averages = {}
    for subset, span in slices.items():
        values = predictions[span]
        averages[frozenset(subset)] = fsum(values) / len(values)

    # Shapley weights average the marginal MPG change over all feature orders.
    weights = [
        1 / (feature_count * comb(feature_count - 1, size))
        for size in range(feature_count)
    ]
    sign = 1 if direction == "good" else -1
    scores = {}
    for name in features:
        scores[name] = sign * fsum(
            weights[len(subset)] * (averages[subset | {name}] - average)
            for subset, average in averages.items()
            if name not in subset
        )

    responsible = [name for name in features if scores[name] > 1e-9]
    responsible.sort(key=scores.__getitem__, reverse=True)
    return {"features": responsible}
