import ezr


def guess(train, test):
    """Return one predicted MPG per test car, in the original order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0] * len(test)}

    features = ["Clndrs", "Volume", "Model", "origin"]

    def feature_row(car):
        return ["?" if car[name] is None else car[name] for name in features]

    table = ezr.Tbl([features] + [feature_row(car) for car in train])
    ratings = [car["Mpg+"] for car in train]
    neighbor_count = min(7, len(train))
    predictions = []

    for car in test:
        row = feature_row(car)
        neighbors = sorted(
            ((ezr.xdist(table, row, other), mpg)
             for other, mpg in zip(table.rows, ratings)),
            key=lambda neighbor: neighbor[0],
        )
        cutoff = neighbors[neighbor_count - 1][0]

        weighted_mpg = total_weight = 0.0
        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (distance * distance + 0.05 ** 2)
            weighted_mpg += weight * mpg
            total_weight += weight

        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
