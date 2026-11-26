import random
from math import comb

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


def blame(train, car, direction):
    """Rank the car's input features by their contribution to good or poor MPG."""
    if not train:
        return {"features": []}

    names = ("Clndrs", "Volume", "Model", "origin")
    targets = [row["Mpg+"] for row in train]
    if min(targets) == max(targets):
        return {"features": []}

    # Encode origin as a category and replace all its indicators together.
    columns = ((0,), (1,), (2,), (3, 4, 5))

    def encode(row):
        return [
            row["Clndrs"],
            row["Volume"],
            row["Model"],
            row["origin"] == 1,
            row["origin"] == 2,
            row["origin"] == 3,
        ]

    background = np.asarray([encode(row) for row in train], dtype=float)
    focal = np.asarray(encode(car), dtype=float)
    model = ExtraTreesRegressor(
        n_estimators=320,
        min_samples_leaf=min(3, max(1, len(train) // 4)),
        random_state=random.randrange(2**32),
    )
    model.fit(background, targets)

    # For each subset, fix its features to the focal car's values and
    # average predictions over the observed values of the remaining features.
    feature_count = len(names)
    subset_count = 1 << feature_count
    samples = np.repeat(background[None, :, :], subset_count, axis=0)
    for subset in range(1, subset_count):
        for index, group in enumerate(columns):
            if subset & (1 << index):
                samples[subset][:, group] = focal[list(group)]

    means = model.predict(samples.reshape(-1, background.shape[1]))
    means = means.reshape(subset_count, len(train)).mean(axis=1)

    # Average each feature's marginal contribution over all feature orders.
    sign = -1 if direction == "poor" else 1
    scores = {}
    for index, name in enumerate(names):
        bit = 1 << index
        contribution = 0.0
        for subset in range(subset_count):
            if subset & bit:
                continue
            size = bin(subset).count("1")
            weight = 1 / (feature_count * comb(feature_count - 1, size))
            contribution += weight * (means[subset | bit] - means[subset])
        scores[name] = sign * contribution

    ranked = sorted(names, key=scores.__getitem__, reverse=True)
    return {"features": [name for name in ranked if scores[name] > 1e-9]}
