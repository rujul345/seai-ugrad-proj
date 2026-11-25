from collections import Counter
from math import fsum

from guess import guess


def blame(train, car, direction):
    """Rank the inputs that push this car's predicted MPG in the given direction."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    baseline = guess(train, [car])["mpg"][0]
    direction_sign = -1 if direction == "poor" else 1
    contributions = {}

    for feature in features:
        frequencies = Counter(example[feature] for example in train)
        frequencies.pop(car[feature], None)
        if not frequencies:
            continue

        # Replace one input at a time, using its observed training frequencies.
        variants = [dict(car, **{feature: value}) for value in frequencies]
        predictions = guess(train, variants)["mpg"]
        contribution = direction_sign * fsum(
            count * (baseline - prediction)
            for count, prediction in zip(frequencies.values(), predictions)
        ) / len(train)

        if contribution > 1e-9:
            contributions[feature] = contribution

    return {
        "features": sorted(contributions, key=contributions.__getitem__, reverse=True)
    }
