import math
import random

from sklearn.ensemble import GradientBoostingRegressor


def blame(train, car, direction):
    """Rank the car's features by their contribution to poor or good MPG."""
    if not train:
        return {"features": []}

    names = ("Clndrs", "Volume", "Model", "origin")
    feature_count = len(names)
    coalition_count = 1 << feature_count
    sample_count = len(train)

    def encode(values):
        cylinders, volume, year, origin = values
        return [cylinders, volume, year, origin == 1, origin == 2, origin == 3]

    background = [tuple(row[name] for name in names) for row in train]
    target = tuple(car[name] for name in names)
    model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=5,
        random_state=random.getrandbits(32),
    )
    model.fit([encode(row) for row in background], [row["Mpg+"] for row in train])

    # For each subset of features, hold those features at the car's values
    # and average predicted MPG over the remaining values from training cars.
    inputs = [
        encode([
            target[index] if mask & (1 << index) else row[index]
            for index in range(feature_count)
        ])
        for mask in range(coalition_count)
        for row in background
    ]
    predictions = model.predict(inputs)
    average_mpg = [
        math.fsum(predictions[start:start + sample_count]) / sample_count
        for start in range(0, len(inputs), sample_count)
    ]

    # Exact Shapley values average each feature's marginal effect over
    # all possible orders in which the features could be added.
    weights = [
        1 / (feature_count * math.comb(feature_count - 1, size))
        for size in range(feature_count)
    ]
    sign = -1 if direction == "poor" else 1
    scores = []
    for index, name in enumerate(names):
        bit = 1 << index
        contribution = math.fsum(
            weights[bin(mask).count("1")] * (average_mpg[mask | bit] - average_mpg[mask])
            for mask in range(coalition_count)
            if not mask & bit
        )
        score = sign * contribution
        if score > 1e-9:
            scores.append((name, score))

    scores.sort(key=lambda item: item[1], reverse=True)
    return {"features": [name for name, _ in scores]}
