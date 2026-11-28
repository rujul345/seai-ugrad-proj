import ezr


def guess(train, test):
    """Return one predicted MPG per test car, in input order.

    A prediction of at least 30.0 meets the fuel-efficiency requirement.
    """
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_weights = (0.5, 2.0, 1.5, 0.25)
    table = ezr.Tbl([
        [*features, "Mpg+"],
        *[[*(car[name] for name in features), car["Mpg+"]] for car in train],
    ])

    predictions = []
    for car in test:
        values = [car[name] for name in features]
        neighbors = []
        for row in table.rows:
            distance_squared = sum(
                weight * ezr.gap(column, value, row[column.at]) ** 2
                for column, value, weight in zip(table.x, values, feature_weights)
            )
            neighbors.append((distance_squared, row[-1]))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        cutoff = neighbors[min(8, len(neighbors) - 1)][0]
        weighted_mpg = total_weight = 0.0
        for distance_squared, mpg in neighbors:
            if distance_squared > cutoff:
                break
            weight = 1.0 / (0.01 + distance_squared)
            weighted_mpg += weight * mpg
            total_weight += weight

        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
