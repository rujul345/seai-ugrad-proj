import random
from math import comb

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def blame(train, car, direction):
    """Rank the input features that push this car's predicted MPG in direction."""
    names = ("Clndrs", "Volume", "Model", "origin")
    groups = ((0,), (1,), (2,), (3, 4, 5))

    def encode(vehicle):
        return [
            vehicle["Clndrs"],
            vehicle["Volume"],
            vehicle["Model"],
            *(int(vehicle["origin"] == origin) for origin in (1, 2, 3)),
        ]

    if not train:
        return {"features": []}

    mpg = [vehicle["Mpg+"] for vehicle in train]
    if min(mpg) == max(mpg):
        return {"features": []}

    reference = np.asarray([encode(vehicle) for vehicle in train], dtype=float)
    target = np.asarray(encode(car), dtype=float)
    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=min(5, max(1, len(train) // 10)),
        random_state=random.getrandbits(32),
    )
    model.fit(reference, mpg)

    # Evaluate every subset against the empirical training baseline.
    # Replace all origin indicators together so origin remains one feature.
    feature_count = len(names)
    subset_count = 1 << feature_count
    batches = np.broadcast_to(reference, (subset_count, *reference.shape)).copy()
    for subset in range(subset_count):
        for index, columns in enumerate(groups):
            if subset & (1 << index):
                batches[subset][:, columns] = target[list(columns)]

    values = model.predict(batches.reshape(-1, reference.shape[1]))
    values = values.reshape(subset_count, len(train)).mean(axis=1)

    # Exact Shapley values average each feature's marginal effect over all
    # possible orders in which the car's features could be introduced.
    sign = -1 if direction == "poor" else 1
    ranked = []
    for index, name in enumerate(names):
        bit = 1 << index
        contribution = sum(
            (values[subset | bit] - values[subset])
            / (feature_count * comb(feature_count - 1, subset.bit_count()))
            for subset in range(subset_count)
            if not subset & bit
        )
        score = sign * contribution
        if score > 1e-9:
            ranked.append((score, name))

    ranked.sort(key=lambda entry: -entry[0])
    return {"features": [name for _, name in ranked]}
