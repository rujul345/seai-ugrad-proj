from itertools import combinations
from math import comb, fsum

from guess import guess


def blame(train, car, direction):
    """Rank input features by their contribution to the car's predicted MPG."""
    if not train:
        return {"features": []}

    columns = ("Clndrs", "Volume", "Model", "origin")
    feature_count = len(columns)
    car_values = tuple(car[column] for column in columns)
    background = [tuple(row[column] for column in columns) for row in train]

    # For each subset, keep the target car's selected features and fill the
    # remaining features jointly from each training car.
    scenarios = {}
    prediction_indices = {}
    for size in range(feature_count + 1):
        for subset in combinations(range(feature_count), size):
            indices = []
            for row in background:
                values = tuple(
                    car_values[index] if index in subset else row[index]
                    for index in range(feature_count)
                )
                if values not in prediction_indices:
                    prediction_indices[values] = len(prediction_indices)
                indices.append(prediction_indices[values])
            scenarios[subset] = indices

    predictions = guess(
        train, [dict(zip(columns, values)) for values in prediction_indices]
    )["mpg"]
    average_mpg = {
        subset: fsum(predictions[index] for index in indices) / len(indices)
        for subset, indices in scenarios.items()
    }

    # Average each feature's marginal effect over all feature orderings.
    sign = -1 if direction == "poor" else 1
    scores = []
    for index, column in enumerate(columns):
        contribution = fsum(
            (average_mpg[tuple(sorted((*subset, index)))] - baseline)
            / (feature_count * comb(feature_count - 1, len(subset)))
            for subset, baseline in average_mpg.items()
            if index not in subset
        )
        scores.append((column, sign * contribution))

    scores.sort(key=lambda item: item[1], reverse=True)
    return {"features": [column for column, score in scores if score > 0]}
