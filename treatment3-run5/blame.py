from math import comb

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def blame(train, car, direction):
    """Rank the input features that push the car's predicted MPG in the given direction."""
    if not train:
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
        n_estimators=180,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=5,
        random_state=0,
    )
    model.fit(background, [row["Mpg+"] for row in train])

    # For each subset, fix those features to the target car's values and
    # average predictions over the remaining values from training cars.
    feature_count = len(names)
    subset_count = 1 << feature_count
    vehicles = np.tile(background, (subset_count, 1, 1))
    for subset in range(subset_count):
        for index, columns in enumerate(groups):
            if subset & (1 << index):
                for column in columns:
                    vehicles[subset, :, column] = target[column]

    predictions = model.predict(vehicles.reshape(-1, background.shape[1]))
    values = predictions.reshape(subset_count, len(train)).mean(axis=1)

    # Average the marginal effect of each feature over all feature orderings.
    weights = [1 / (feature_count * comb(feature_count - 1, size))
               for size in range(feature_count)]
    sign = -1 if direction == "poor" else 1
    scores = {}
    for index, name in enumerate(names):
        bit = 1 << index
        contribution = sum(
            weights[bin(subset).count("1")] * (values[subset | bit] - values[subset])
            for subset in range(subset_count)
            if not subset & bit
        )
        scores[name] = sign * contribution

    ranked = sorted(names, key=scores.__getitem__, reverse=True)
    return {"features": [name for name in ranked if scores[name] > 1e-9]}
