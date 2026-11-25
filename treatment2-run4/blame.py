from collections import Counter
from math import fsum

from guess import guess


def blame(train, car, direction):
    """Rank the input features that contribute to poor or good predicted MPG."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    original = {name: car[name] for name in features}
    baseline = guess(train, [original])["mpg"][0]
    sign = 1 if direction == "good" else -1
    ranked = []

    for name in features:
        counts = Counter(example[name] for example in train)
        alternatives = [
            (value, count)
            for value, count in counts.items()
            if value != original[name]
        ]
        if not alternatives:
            continue

        variants = [dict(original, **{name: value}) for value, _ in alternatives]
        predictions = guess(train, variants)["mpg"]

        # Average the MPG change over the training distribution for this
        # feature, holding the other inputs fixed.
        impact = fsum(
            count * (baseline - prediction)
            for (_, count), prediction in zip(alternatives, predictions)
        ) / len(train)

        score = sign * impact
        if score > 1e-9:
            ranked.append((score, name))

    ranked.sort(key=lambda item: -item[0])
    return {"features": [name for _, name in ranked]}
