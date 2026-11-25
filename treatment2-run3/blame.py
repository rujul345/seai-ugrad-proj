from math import comb

from guess import guess


def blame(train, car, direction):
    """Rank the input features that push this car's predicted MPG in the requested direction."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_count = len(features)
    full_mask = (1 << feature_count) - 1
    target = tuple(car[name] for name in features)
    background = [tuple(example[name] for name in features) for example in train]

    # For each subset, keep the target's selected inputs and fill the
    # remaining inputs together from each training car.
    coalition_rows = []
    prediction_keys = {}
    for mask in range(full_mask + 1):
        rows = []
        for example in background:
            row = tuple(
                target[index] if mask & (1 << index) else example[index]
                for index in range(feature_count)
            )
            rows.append(row)
            prediction_keys.setdefault(row, len(prediction_keys))
        coalition_rows.append(rows)

    test = [dict(zip(features, row)) for row in prediction_keys]
    predictions = guess(train, test)["mpg"]
    coalition_mpg = [
        sum(predictions[prediction_keys[row]] for row in rows) / len(rows)
        for rows in coalition_rows
    ]

    # Shapley weights average each feature's MPG change over all orders
    # in which the target's inputs could be added.
    sign = -1 if direction == "poor" else 1
    contributions = []
    for index, name in enumerate(features):
        bit = 1 << index
        contribution = 0.0
        for mask in range(full_mask + 1):
            if mask & bit:
                continue
            subset_size = bin(mask).count("1")
            weight = 1 / (feature_count * comb(feature_count - 1, subset_size))
            contribution += weight * (coalition_mpg[mask | bit] - coalition_mpg[mask])

        score = sign * contribution
        if score > 1e-9:
            contributions.append((name, score))

    contributions.sort(key=lambda item: -item[1])
    return {"features": [name for name, score in contributions]}
