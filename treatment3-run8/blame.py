from math import comb
from random import randrange

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def blame(train, car, direction):
    """Rank the inputs that push this car's predicted MPG in the given direction."""
    if direction not in ("poor", "good"):
        raise ValueError("direction must be 'poor' or 'good'")
    if not train:
        return {"features": []}

    mpg = [row["Mpg+"] for row in train]
    if min(mpg) == max(mpg):
        return {"features": []}

    names = ("Clndrs", "Volume", "Model", "origin")
    groups = ((0,), (1,), (2,), (3, 4, 5))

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
    model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=min(5, max(1, len(train) // 10)),
        random_state=randrange(2**32),
    )
    model.fit(background, mpg)

    # Measure average predicted MPG for each subset of the car's inputs,
    # filling the remaining inputs from each training car in turn.
    count = len(names)
    subset_values = []
    for mask in range(1 << count):
        mixed = background.copy()
        for index, columns in enumerate(groups):
            if mask & (1 << index):
                mixed[:, columns] = target[list(columns)]
        subset_values.append(float(model.predict(mixed).mean()))

    # Exact Shapley values average each input's effect over all input orders.
    sign = 1 if direction == "good" else -1
    scores = []
    for index in range(count):
        bit = 1 << index
        contribution = sum(
            (subset_values[mask | bit] - subset_values[mask])
            / (count * comb(count - 1, mask.bit_count()))
            for mask in range(1 << count)
            if not mask & bit
        )
        scores.append(sign * contribution)

    ranked = sorted(range(count), key=lambda index: -scores[index])
    return {"features": [names[index] for index in ranked if scores[index] > 1e-9]}
