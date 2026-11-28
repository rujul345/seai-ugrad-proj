import ezr


def guess(train, test):
    """Return one predicted MPG per test car, in input order.

    A prediction of at least 30.0 meets the fuel-efficiency requirement.
    """
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    features = ["Clndrs", "Volume", "Model", "origin"]
    feature_weights = (0.30, 1.00, 1.00, 0.10)

    def feature_row(car):
        values = [car.get(name) for name in features]
        return ["?" if value is None else value for value in values]

    mpg_values = [float(car["Mpg+"]) for car in train]
    table = ezr.Tbl([features, *(feature_row(car) for car in train)])
    predictions = []

    for car in test:
        query = feature_row(car)
        neighbors = []
        for row, mpg in zip(table.rows, mpg_values):
            distance_squared = sum(
                weight * ezr.gap(col, query[col.at], row[col.at]) ** 2
                for col, weight in zip(table.x, feature_weights)
                if query[col.at] != "?"
            )
            neighbors.append((distance_squared, mpg))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        cutoff = neighbors[min(12, len(neighbors)) - 1][0]
        smoothing = max(0.0025, cutoff * 0.15)
        weighted_mpg = total_weight = 0.0
        for distance_squared, mpg in neighbors:
            if distance_squared > cutoff:
                break
            weight = 1.0 / (distance_squared + smoothing)
            weighted_mpg += weight * mpg
            total_weight += weight
        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
