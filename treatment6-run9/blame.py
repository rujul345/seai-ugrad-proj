from collections import Counter
from math import fsum

from guess import guess


def blame(train, car, direction):
    """Rank input features that push the car's predicted MPG in the given direction."""
    features = ("Clndrs", "Volume", "Model", "origin")
    reference = [row for row in train if row["car_id"] != car["car_id"]]
    if not reference:
        return {"features": []}

    query = {name: car[name] for name in features}
    baseline = guess(reference, [query])["mpg"][0]
    sign = 1 if direction == "good" else -1
    contributions = {}

    for name in features:
        frequencies = Counter(row[name] for row in reference)
        frequencies.pop(query[name], None)
        if not frequencies:
            continue

        alternatives = [dict(query, **{name: value}) for value in frequencies]
        predictions = guess(reference, alternatives)["mpg"]
        contribution = sign * fsum(
            count * (baseline - prediction)
            for count, prediction in zip(frequencies.values(), predictions)
        ) / len(reference)

        if contribution > 1e-9:
            contributions[name] = contribution

    return {"features": sorted(contributions, key=contributions.get, reverse=True)}
