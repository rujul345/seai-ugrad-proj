from math import comb

from guess import guess


def blame(train, car, direction):
    """Rank the car's input features by their contribution to predicted MPG."""
    if not train:
        return {"features": []}

    columns = ("Clndrs", "Volume", "Model", "origin")
    count = len(columns)
    subset_count = 1 << count
    car_values = tuple(car[column] for column in columns)

    # For each subset, keep the car's values for those features and take
    # the remaining values together from each training car.
    rows = []
    row_indices = {}
    subset_indices = []
    for subset in range(subset_count):
        indices = []
        for reference in train:
            values = tuple(
                car_values[index] if subset & (1 << index) else reference[column]
                for index, column in enumerate(columns)
            )
            if values not in row_indices:
                row_indices[values] = len(rows)
                rows.append(dict(zip(columns, values)))
            indices.append(row_indices[values])
        subset_indices.append(indices)

    # Predict all combinations with the same fitted forest.
    predictions = guess(train, rows)["mpg"]
    means = [
        sum(predictions[index] for index in indices) / len(indices)
        for indices in subset_indices
    ]

    # Average the effect of adding each feature over every order in which
    # the features can be introduced.
    sign = 1 if direction == "good" else -1
    ranked = []
    for index, column in enumerate(columns):
        bit = 1 << index
        contribution = 0.0
        for subset in range(subset_count):
            if subset & bit:
                continue
            size = bin(subset).count("1")
            weight = 1 / (count * comb(count - 1, size))
            contribution += weight * (means[subset | bit] - means[subset])
        score = sign * contribution
        if score > 1e-12:
            ranked.append((score, column))

    ranked.sort(key=lambda entry: -entry[0])
    return {"features": [column for _, column in ranked]}
