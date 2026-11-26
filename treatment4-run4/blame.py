from itertools import combinations
from math import comb, fsum

from guess import guess


def blame(train, car, direction):
    """Rank input features that push this car's predicted MPG in the given direction."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    count = len(features)
    coalitions = [
        subset
        for size in range(count + 1)
        for subset in combinations(features, size)
    ]

    # Keep the selected features from this car and take the others from
    # each training car. Average the predictions over those backgrounds.
    hybrids = []
    coalition_slices = {}
    for subset in coalitions:
        start = len(hybrids)
        fixed = {feature: car[feature] for feature in subset}
        if len(subset) == count:
            hybrids.append(fixed)
        else:
            hybrids.extend(
                {
                    feature: fixed.get(feature, background[feature])
                    for feature in features
                }
                for background in train
            )
        coalition_slices[frozenset(subset)] = slice(start, len(hybrids))

    predictions = guess(train, hybrids)["mpg"]
    values = {
        subset: fsum(predictions[indices]) / (indices.stop - indices.start)
        for subset, indices in coalition_slices.items()
    }

    # Average each feature's marginal effect over all feature orderings.
    sign = 1 if direction == "good" else -1
    scores = {}
    for feature in features:
        scores[feature] = sign * fsum(
            (values[subset | {feature}] - value)
            / (count * comb(count - 1, len(subset)))
            for subset, value in values.items()
            if feature not in subset
        )

    ranked = sorted(features, key=scores.__getitem__, reverse=True)
    return {"features": [feature for feature in ranked if scores[feature] > 1e-9]}
