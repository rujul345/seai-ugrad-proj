from collections import Counter

from guess import guess


def blame(train, car, direction):
    """Rank inputs by how much they support the requested MPG direction."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    query = {name: car[name] for name in features}
    replacements = []
    weights = []

    for name in features:
        counts = Counter(row[name] for row in train if row[name] != query[name])
        for value, count in counts.items():
            replacements.append({**query, name: value})
            weights.append((name, count))

    baseline, *predictions = guess(train, [query, *replacements])["mpg"]
    sign = 1 if direction == "good" else -1
    scores = dict.fromkeys(features, 0.0)

    # Average the MPG change over the observed values of each input.
    # Replacing a value with itself contributes zero.
    for (name, count), prediction in zip(weights, predictions):
        scores[name] += sign * count * (baseline - prediction) / len(train)

    return {
        "features": sorted(
            (name for name in features if scores[name] > 1e-9),
            key=scores.get,
            reverse=True,
        )
    }
