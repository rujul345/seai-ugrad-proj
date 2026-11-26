from itertools import combinations
from math import comb, fsum

from guess import guess


def blame(train, car, direction):
    """Rank the input features that move this car's predicted MPG in direction."""
    if not train:
        return {"features": []}

    columns = ("Clndrs", "Volume", "Model", "origin")
    feature_count = len(columns)
    subsets = [
        frozenset(subset)
        for size in range(feature_count + 1)
        for subset in combinations(columns, size)
    ]
    all_columns = frozenset(columns)
    target = {column: car[column] for column in columns}
    cars = []
    spans = {}

    # For each subset, fix those features to the target car's values and
    # take the remaining features together from each training car.
    for subset in subsets:
        start = len(cars)
        if subset == all_columns:
            cars.append(target)
        else:
            cars.extend(
                {
                    column: target[column] if column in subset else reference[column]
                    for column in columns
                }
                for reference in train
            )
        spans[subset] = (start, len(cars))

    predictions = guess(train, cars)["mpg"]
    average_mpg = {
        subset: fsum(predictions[start:end]) / (end - start)
        for subset, (start, end) in spans.items()
    }

    # Average each feature's marginal MPG effect over all feature orderings.
    scores = {}
    sign = 1 if direction == "good" else -1
    for column in columns:
        scores[column] = sign * fsum(
            (average_mpg[subset | {column}] - average_mpg[subset])
            / (feature_count * comb(feature_count - 1, len(subset)))
            for subset in subsets
            if column not in subset
        )

    return {
        "features": [
            column
            for column in sorted(columns, key=scores.get, reverse=True)
            if scores[column] > 1e-9
        ]
    }
