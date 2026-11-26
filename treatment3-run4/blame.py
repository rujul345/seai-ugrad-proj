from math import comb, fsum
from random import randrange

from sklearn.ensemble import GradientBoostingRegressor


def blame(train, car, direction):
    """Rank the car's input features by their contribution in the given MPG direction."""
    if not train:
        return {"features": []}

    numeric_columns = ("Clndrs", "Volume", "Model")
    columns = numeric_columns + ("origin",)
    defaults = {}
    for column in numeric_columns:
        values = [row[column] for row in train if row[column] is not None]
        defaults[column] = sum(values) / len(values) if values else 0.0

    def encode(row):
        numeric = [
            row[column] if row[column] is not None else defaults[column]
            for column in numeric_columns
        ]
        return numeric + [int(row["origin"] == origin) for origin in (1, 2, 3)]

    background = [encode(row) for row in train]
    target = encode(car)
    model = GradientBoostingRegressor(
        n_estimators=160,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=4,
        random_state=randrange(2**32),
    )
    model.fit(background, [row["Mpg+"] for row in train])

    # Average over training rows for each subset of retained car features.
    # Treat the three encoded origin values as a single feature.
    feature_count = len(columns)
    encoded_groups = (0, 1, 2, 3, 3, 3)
    subset_values = []
    for subset in range(1 << feature_count):
        retained = [bool(subset & (1 << group)) for group in encoded_groups]
        hybrids = [
            [value if keep else reference for keep, value, reference in zip(
                retained, target, row
            )]
            for row in background
        ]
        subset_values.append(fsum(model.predict(hybrids)) / len(background))

    # Shapley values average each feature's marginal effect over all orders.
    sign = -1 if direction == "poor" else 1
    scores = []
    for index, column in enumerate(columns):
        bit = 1 << index
        contribution = fsum(
            (subset_values[subset | bit] - value)
            / (feature_count * comb(feature_count - 1, subset.bit_count()))
            for subset, value in enumerate(subset_values)
            if not subset & bit
        )
        score = sign * contribution
        if score > 1e-9:
            scores.append((column, score))

    scores.sort(key=lambda item: -item[1])
    return {"features": [column for column, _ in scores]}
