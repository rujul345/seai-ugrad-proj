from collections import Counter
from math import fsum

from guess import guess


def blame(train, car, direction):
    """Rank input features by their contribution to good or poor predicted MPG."""
    features = ("Clndrs", "Volume", "Model", "origin")
    reference = [row for row in train if row["car_id"] != car["car_id"]]
    if not reference:
        return {"features": []}

    query = {name: car[name] for name in features}
    queries = [query]
    replacements = {}

    for name in features:
        counts = Counter(row[name] for row in reference)
        replacements[name] = []
        for value, count in counts.items():
            if value == query[name]:
                continue
            replacements[name].append((len(queries), count))
            queries.append({**query, name: value})

    predictions = guess(reference, queries)["mpg"]
    baseline = predictions[0]
    sign = 1 if direction == "good" else -1
    scores = {
        name: sign * fsum(
            count * (baseline - predictions[index])
            for index, count in replacements[name]
        ) / len(reference)
        for name in features
    }

    return {
        "features": sorted(
            (name for name in features if scores[name] > 1e-9),
            key=scores.__getitem__,
            reverse=True,
        )
    }
