from math import comb

from guess import guess


def blame(train, car, direction):
    """Rank the car's input features by their contribution to predicted MPG."""
    features = ("Clndrs", "Volume", "Model", "origin")
    reference = [known for known in train if known["car_id"] != car["car_id"]]
    if not reference:
        return {"features": []}

    feature_count = len(features)
    full_mask = (1 << feature_count) - 1
    car_values = tuple(car[name] for name in features)

    # Average over real reference cars to preserve relationships among
    # the reference values used together in each prediction.
    backgrounds = {}
    for known in reference:
        values = tuple(known[name] for name in features)
        backgrounds[values] = backgrounds.get(values, 0) + 1

    mixtures = []
    prediction_inputs = {}
    for mask in range(full_mask + 1):
        counts = {}
        for values, frequency in backgrounds.items():
            mixed = tuple(
                car_values[index] if mask & (1 << index) else value
                for index, value in enumerate(values)
            )
            counts[mixed] = counts.get(mixed, 0) + frequency
            if mixed not in prediction_inputs:
                prediction_inputs[mixed] = dict(zip(features, mixed))
        mixtures.append(counts)

    predictions = dict(zip(
        prediction_inputs,
        guess(reference, list(prediction_inputs.values()))["mpg"],
    ))
    averages = [
        sum(predictions[values] * count for values, count in counts.items())
        / len(reference)
        for counts in mixtures
    ]

    # Average each feature's marginal effect over all insertion orders.
    sign = 1 if direction == "good" else -1
    scores = {}
    for index, name in enumerate(features):
        bit = 1 << index
        contribution = sum(
            (averages[mask | bit] - averages[mask])
            / (feature_count * comb(feature_count - 1, bin(mask).count("1")))
            for mask in range(full_mask + 1)
            if not mask & bit
        )
        scores[name] = sign * contribution

    ranked = sorted(features, key=lambda name: (-scores[name], name))
    return {"features": [name for name in ranked if scores[name] > 1e-9]}
