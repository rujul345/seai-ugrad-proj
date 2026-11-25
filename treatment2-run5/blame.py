from math import comb

from guess import guess


def blame(train, car, direction):
    """Rank the car's input features by their contribution to predicted MPG."""
    if not train:
        return {"features": []}

    columns = ("Volume", "Model", "Clndrs", "origin")
    feature_count = len(columns)
    masks = range(1 << feature_count)
    queries = [
        {
            column: car[column]
            for index, column in enumerate(columns)
            if mask & (1 << index)
        }
        for mask in masks
    ]
    predictions = guess(train, queries)["mpg"]
    sign = -1 if direction == "poor" else 1
    scores = {}

    for index, column in enumerate(columns):
        bit = 1 << index
        contribution = 0.0
        for mask in masks:
            if mask & bit:
                continue
            # Average the marginal MPG change over all feature orderings.
            weight = 1 / (feature_count * comb(feature_count - 1, mask.bit_count()))
            contribution += weight * (predictions[mask | bit] - predictions[mask])
        scores[column] = sign * contribution

    ranked = sorted(columns, key=scores.__getitem__, reverse=True)
    return {"features": [column for column in ranked if scores[column] > 1e-9]}
