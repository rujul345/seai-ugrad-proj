from math import comb

from guess import guess


def blame(train, car, direction):
    """Rank the input features that move predicted MPG in the given direction."""
    features = ("Clndrs", "Volume", "Model", "origin")
    reference = [row for row in train if row["car_id"] != car["car_id"]]
    if not reference:
        return {"features": []}

    # Sample evenly across the observed MPG range by rank.
    ordered = sorted(reference, key=lambda row: (row["Mpg+"], row["car_id"]))
    count = min(8, len(ordered))
    backgrounds = [
        ordered[(2 * i + 1) * len(ordered) // (2 * count)]
        for i in range(count)
    ]

    size = len(features)
    subset_count = 1 << size
    query_indices = {}
    queries = []
    subset_indices = []
    for mask in range(subset_count):
        indices = []
        for background in backgrounds:
            values = tuple(
                (car if mask & (1 << i) else background)[name]
                for i, name in enumerate(features)
            )
            if values not in query_indices:
                query_indices[values] = len(queries)
                queries.append(dict(zip(features, values)))
            indices.append(query_indices[values])
        subset_indices.append(indices)

    predictions = guess(reference, queries)["mpg"]
    means = [
        sum(predictions[index] for index in indices) / count
        for indices in subset_indices
    ]

    # Average each feature's marginal effect over all feature orderings.
    sign = 1 if direction == "good" else -1
    scores = {}
    for i, name in enumerate(features):
        bit = 1 << i
        contribution = sum(
            (means[mask | bit] - means[mask])
            / (size * comb(size - 1, mask.bit_count()))
            for mask in range(subset_count)
            if not mask & bit
        )
        scores[name] = sign * contribution

    ranked = sorted(features, key=scores.__getitem__, reverse=True)
    return {"features": [name for name in ranked if scores[name] > 1e-9]}
