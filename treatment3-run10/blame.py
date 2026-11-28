def blame(train, car, direction):
    """Rank the car's input features by their contribution to MPG in direction."""
    if not train:
        return {"features": []}

    import random
    from math import comb

    import numpy as np
    from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor

    columns = ("Clndrs", "Volume", "Model", "origin")

    def encode(row):
        origin = row["origin"]
        return [
            row["Clndrs"],
            row["Volume"],
            row["Model"],
            int(origin == 1),
            int(origin == 2),
            int(origin == 3),
        ]

    background = np.asarray([encode(row) for row in train], dtype=float)
    target = np.asarray(encode(car), dtype=float)
    mpg = [row["Mpg+"] for row in train]
    if min(mpg) == max(mpg):
        return {"features": []}

    models = (
        GradientBoostingRegressor(
            n_estimators=160,
            learning_rate=0.04,
            max_depth=2,
            min_samples_leaf=4,
            random_state=random.randrange(2**32),
        ),
        ExtraTreesRegressor(
            n_estimators=256,
            min_samples_leaf=3,
            random_state=random.randrange(2**32),
        ),
    )
    for model in models:
        model.fit(background, mpg)

    # Keep the origin indicators together when substituting feature values.
    groups = (slice(0, 1), slice(1, 2), slice(2, 3), slice(3, 6))
    feature_count = len(columns)
    subset_count = 1 << feature_count
    samples = np.repeat(background[np.newaxis, :, :], subset_count, axis=0)
    for mask in range(subset_count):
        for index, group in enumerate(groups):
            if mask & (1 << index):
                samples[mask, :, group] = target[group]

    # Compute the mean predicted MPG for each subset of fixed features.
    flat_samples = samples.reshape(-1, background.shape[1])
    predictions = sum(model.predict(flat_samples) for model in models) / len(models)
    subset_mpg = predictions.reshape(subset_count, len(train)).mean(axis=1)

    # Average marginal contributions over all possible feature orderings.
    scores = []
    sign = 1 if direction == "good" else -1
    for index in range(feature_count):
        bit = 1 << index
        contribution = 0.0
        for mask in range(subset_count):
            if mask & bit:
                continue
            size = bin(mask).count("1")
            weight = 1 / (feature_count * comb(feature_count - 1, size))
            contribution += weight * (subset_mpg[mask | bit] - subset_mpg[mask])
        scores.append(sign * contribution)

    ranked = sorted(range(feature_count), key=lambda index: -scores[index])
    return {"features": [columns[index] for index in ranked if scores[index] > 1e-9]}
