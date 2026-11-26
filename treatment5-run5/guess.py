import ezr


def guess(train, test):
    """Return one predicted MPG per test car, in the same order as test."""
    features = ["Clndrs", "Volume", "Model", "origin"]

    def feature_row(car):
        return [car[name] if car[name] is not None else "?" for name in features]

    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [30.0 for _ in test]}

    table = ezr.Tbl([features + ["Mpg+"]] + [
        feature_row(car) + [car["Mpg+"]] for car in train
    ])
    feature_weights = (0.5, 2.0, 1.0, 0.08)
    predictions = []

    for car in test:
        row = feature_row(car)
        neighbors = []
        for example in table.rows:
            distance_squared = sum(
                weight * ezr.gap(col, row[col.at], example[col.at]) ** 2
                for col, weight in zip(table.x, feature_weights)
            )
            neighbors.append((distance_squared, example[-1]))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        cutoff = neighbors[min(7, len(neighbors) - 1)][0]
        weighted_mpg = total_weight = 0.0
        for distance_squared, mpg in neighbors:
            if distance_squared > cutoff:
                break
            weight = 1.0 / (0.01 + distance_squared)
            weighted_mpg += weight * mpg
            total_weight += weight
        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
