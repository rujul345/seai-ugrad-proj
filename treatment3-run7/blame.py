import random
from math import comb

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def blame(train, car, direction):
    """Rank the inputs that push this car's predicted MPG in the given direction."""
    if not train:
        return {"features": []}

    names = ("Clndrs", "Volume", "Model", "origin")
    groups = ((0,), (1,), (2,), (3, 4, 5))

    def encode(row):
        return [
            row["Clndrs"],
            row["Volume"],
            row["Model"],
            int(row["origin"] == 1),
            int(row["origin"] == 2),
            int(row["origin"] == 3),
        ]

    background = np.asarray([encode(row) for row in train], dtype=float)
    target = np.asarray(encode(car), dtype=float)
    mpg = [row["Mpg+"] for row in train]
    model = GradientBoostingRegressor(
        n_estimators=160,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=5,
        random_state=random.getrandbits(32),
    )
    model.fit(background, mpg)

    # For each subset, fix those inputs to the car's values and average
    # predictions over training rows for the remaining inputs.
    feature_count = len(names)
    subset_count = 1 << feature_count
    rows = np.repeat(background[np.newaxis, :, :], subset_count, axis=0)
    for subset in range(subset_count):
        for index, columns in enumerate(groups):
            if subset & (1 << index):
                rows[subset][:, columns] = target[list(columns)]

    predictions = model.predict(rows.reshape(-1, background.shape[1]))
    subset_values = predictions.reshape(subset_count, len(train)).mean(axis=1)

    # Average each input's marginal effect over all orders of adding inputs.
    signed_scores = []
    sign = -1 if direction == "poor" else 1
    for index in range(feature_count):
        bit = 1 << index
        contribution = 0.0
        for subset in range(subset_count):
            if subset & bit:
                continue
            size = bin(subset).count("1")
            weight = 1 / (feature_count * comb(feature_count - 1, size))
            contribution += weight * (
                subset_values[subset | bit] - subset_values[subset]
            )
        signed_scores.append(sign * contribution)

    ranked = sorted(range(feature_count), key=lambda index: -signed_scores[index])
    return {"features": [names[index] for index in ranked if signed_scores[index] > 1e-9]}
