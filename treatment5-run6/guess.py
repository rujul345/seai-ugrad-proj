import ezr


def guess(train, test):
    """Return one predicted MPG per test car, in input order.

    A prediction of at least 30.0 meets the minimum MPG requirement.
    """
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    features = ("Clndrs", "Volume", "Model", "origin")
    names = [*features, "Mpg+"]
    table = ezr.Tbl(
        [names] + [[car[name] for name in names] for car in train]
    )
    feature_weights = (0.6, 2.0, 1.5, 0.15)
    average_mpg = ezr.mid(table.y[0])
    predictions = []

    for car in test:
        observed = [
            (col, car[name], weight)
            for col, name, weight in zip(table.x, features, feature_weights)
            if car[name] is not None
        ]
        if not observed:
            predictions.append(float(average_mpg))
            continue

        neighbors = []
        for row in table.rows:
            distance_squared = sum(
                weight * ezr.gap(col, value, row[col.at]) ** 2
                for col, value, weight in observed
            )
            neighbors.append((distance_squared, row[-1]))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        weighted_mpg = 0.0
        total_weight = 0.0
        cutoff = neighbors[min(11, len(neighbors) - 1)][0]
        for distance_squared, mpg in neighbors:
            if distance_squared > cutoff:
                break
            weight = 1.0 / (0.025 + distance_squared)
            weighted_mpg += weight * mpg
            total_weight += weight

        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
