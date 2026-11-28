from math import comb

from guess import guess


def blame(train, car, direction):
    """Rank the inputs that push this car's predicted MPG in the given direction."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_count = len(features)
    full_mask = (1 << feature_count) - 1

    # For each subset, keep those inputs from the car and take the remaining
    # inputs together from each training car.
    examples = []
    for mask in range(full_mask):
        for reference in train:
            examples.append({
                name: car[name] if mask & (1 << index) else reference[name]
                for index, name in enumerate(features)
            })
    examples.append({name: car[name] for name in features})

    predictions = guess(train, examples)["mpg"]
    reference_count = len(train)
    averages = [
        sum(predictions[start:start + reference_count]) / reference_count
        for start in range(0, full_mask * reference_count, reference_count)
    ]
    averages.append(predictions[-1])

    sign = -1 if direction == "poor" else 1
    contributions = []
    for index, name in enumerate(features):
        bit = 1 << index
        # Shapley weights give each possible subset size equal total weight.
        contribution = sum(
            (averages[mask | bit] - averages[mask])
            / (feature_count * comb(feature_count - 1, mask.bit_count()))
            for mask in range(full_mask)
            if not mask & bit
        )
        score = sign * contribution
        if score > 1e-9:
            contributions.append((name, score))

    contributions.sort(key=lambda item: item[1], reverse=True)
    return {"features": [name for name, _ in contributions]}
