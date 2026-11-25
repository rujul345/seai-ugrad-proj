from collections import Counter
from math import comb
from statistics import median, median_low

from guess import guess


def blame(train, car, direction):
    """Rank the input features that push this car's predicted MPG in direction."""
    reference = [row for row in train if row["car_id"] != car["car_id"]]
    if not reference:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    origins = Counter(row["origin"] for row in reference)
    baseline = {
        "Clndrs": median_low(row["Clndrs"] for row in reference),
        "Volume": median(row["Volume"] for row in reference),
        "Model": median_low(row["Model"] for row in reference),
        "origin": min(origins, key=lambda origin: (-origins[origin], origin)),
    }

    # Each mask selects which of the car's values replace the baseline values.
    feature_count = len(features)
    masks = range(1 << feature_count)
    queries = [
        {
            **{
                name: car[name] if mask & (1 << index) else baseline[name]
                for index, name in enumerate(features)
            },
            "car_id": car["car_id"],
            "HpX": car["HpX"],
        }
        for mask in masks
    ]
    predictions = guess(reference, queries)["mpg"]

    # Average each feature's effect over every order of adding the features.
    sign = 1 if direction == "good" else -1
    scores = {}
    for index, name in enumerate(features):
        bit = 1 << index
        effect = sum(
            (predictions[mask | bit] - predictions[mask])
            / (feature_count * comb(feature_count - 1, bin(mask).count("1")))
            for mask in masks
            if not mask & bit
        )
        scores[name] = sign * effect

    return {
        "features": [
            name
            for name in sorted(features, key=scores.__getitem__, reverse=True)
            if scores[name] > 0
        ]
    }
