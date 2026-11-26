import random
from math import comb

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def blame(train, car, direction):
    """Rank the car's features by their signed contribution to predicted MPG."""
    if not train:
        return {"features": []}

    mpg = [row["Mpg+"] for row in train]
    if min(mpg) == max(mpg):
        return {"features": []}

    names = ("Clndrs", "Volume", "Model", "origin")
    encoded_columns = ((0,), (1,), (2,), (3, 4))

    def encode(row):
        return [
            row["Clndrs"],
            row["Volume"],
            row["Model"],
            int(row["origin"] == 2),
            int(row["origin"] == 3),
        ]

    background = np.asarray([encode(row) for row in train], dtype=float)
    target = np.asarray(encode(car), dtype=float)
    trees = ExtraTreesRegressor(
        n_estimators=256,
        min_samples_leaf=3,
        random_state=random.randrange(2**32),
    )
    boosting = GradientBoostingRegressor(
        n_estimators=120,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=5,
        random_state=random.randrange(2**32),
    )
    trees.fit(background, mpg)
    boosting.fit(background, mpg)

    # For each feature subset, hold the car's values fixed and average
    # predictions over training rows for the remaining features.
    feature_count = len(names)
    subset_count = 1 << feature_count
    rows = np.tile(background, (subset_count, 1, 1))
    for mask in range(subset_count):
        for index, columns in enumerate(encoded_columns):
            if mask & (1 << index):
                for column in columns:
                    rows[mask, :, column] = target[column]

    flat_rows = rows.reshape(-1, background.shape[1])
    predictions = (trees.predict(flat_rows) + boosting.predict(flat_rows)) / 2
    subset_mpg = predictions.reshape(subset_count, len(train)).mean(axis=1)

    # Average each feature's marginal effect over all feature orderings.
    sign = -1 if direction == "poor" else 1
    ranked = []
    for index, name in enumerate(names):
        bit = 1 << index
        contribution = 0.0
        for mask in range(subset_count):
            if mask & bit:
                continue
            size = bin(mask).count("1")
            weight = 1 / (feature_count * comb(feature_count - 1, size))
            contribution += weight * (subset_mpg[mask | bit] - subset_mpg[mask])
        score = sign * contribution
        if score > 1e-9:
            ranked.append((score, name))

    ranked.sort(key=lambda item: -item[0])
    return {"features": [name for _, name in ranked]}
