from collections import Counter
from math import fsum

from guess import guess


def blame(train, car, direction):
    """Rank the car's input values by their directional effect on predicted MPG."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    query = {name: car[name] for name in features}
    queries = [query]
    replacements = {}

    for name in features:
        if query[name] is None:
            continue

        counts = Counter(row[name] for row in train if row[name] is not None)
        start = len(queries)
        frequencies = []
        for value, count in sorted(counts.items()):
            if value != query[name]:
                queries.append({**query, name: value})
                frequencies.append(count)

        if frequencies:
            replacements[name] = (start, frequencies, sum(counts.values()))

    if not replacements:
        return {"features": []}

    predicted = guess(train, queries)["mpg"]
    original = predicted[0]
    sign = 1 if direction == "good" else -1
    effects = {}

    # Compare each value with the observed alternatives while holding
    # the car's other inputs fixed.
    for name, (start, frequencies, total) in replacements.items():
        effect = sign * fsum(
            count * (original - predicted[start + offset])
            for offset, count in enumerate(frequencies)
        ) / total
        if effect > 1e-9:
            effects[name] = effect

    return {"features": sorted(effects, key=effects.__getitem__, reverse=True)}
