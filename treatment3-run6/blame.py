import random
from math import comb

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def blame(train, car, direction):
    """Rank the input features that push this car's MPG in the given direction."""
    if not train:
        return {"features": []}

    names = ("Clndrs", "Volume", "Model", "origin")
    groups = ((0,), (1,), (2,), (3, 4, 5))

    def encode(row):
        return [
            row["Clndrs"],
            row["Volume"],
            row["Model"],
            row["origin"] == 1,
            row["origin"] == 2,
            row["origin"] == 3,
        ]

    background = np.array([encode(row) for row in train], dtype=float)
    target = np.array(encode(car), dtype=float)
    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=5,
        random_state=random.randrange(2**32),
    )
    model.fit(background, [row["Mpg+"] for row in train])

    # Estimate expected MPG for each subset of the car's known input values.
    # Replace all three origin indicators together to preserve valid categories.
    count = len(names)
    expected_mpg = []
    for subset in range(1 << count):
        rows = background.copy()
        for index, columns in enumerate(groups):
            if subset & (1 << index):
                rows[:, columns] = target[list(columns)]
        expected_mpg.append(float(model.predict(rows).mean()))

    # Average each feature's marginal effect over all input orderings.
    sign = -1 if direction == "poor" else 1
    scores = []
    for index in range(count):
        bit = 1 << index
        contribution = sum(
            (expected_mpg[subset | bit] - expected_mpg[subset])
            / (count * comb(count - 1, subset.bit_count()))
            for subset in range(1 << count)
            if not subset & bit
        )
        scores.append(sign * contribution)

    ranked = sorted(range(count), key=lambda index: -scores[index])
    return {"features": [names[index] for index in ranked if scores[index] > 1e-9]}
