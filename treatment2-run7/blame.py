from math import fsum

from guess import guess


def blame(train, car, direction):
    """Rank input features whose observed values favor the requested MPG direction."""
    features = ("Clndrs", "Volume", "Model", "origin")
    references = [known for known in train if known["car_id"] != car["car_id"]]
    if not references:
        return {"features": []}

    baseline = guess(references, [car])["mpg"][0]
    sign = 1 if direction == "good" else -1
    ranked = []

    for feature in features:
        # Change one feature at a time, weighting replacements by their
        # frequency among the reference cars.
        counts = {}
        for known in references:
            value = known[feature]
            if value != car[feature]:
                counts[value] = counts.get(value, 0) + 1

        alternatives = [dict(car, **{feature: value}) for value in counts]
        predictions = guess(references, alternatives)["mpg"]
        contribution = sign * fsum(
            count * (baseline - prediction)
            for count, prediction in zip(counts.values(), predictions)
        ) / len(references)

        if contribution > 1e-9:
            ranked.append((feature, contribution))

    ranked.sort(key=lambda item: -item[1])
    return {"features": [feature for feature, _ in ranked]}
