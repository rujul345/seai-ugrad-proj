import ezr


def guess(train, test):
    """Predict MPG in test order. A prediction of 30.0 or more meets the minimum."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for car in test]}

    features = ["Clndrs", "Volume", "Model", "origin"]
    target = "Mpg+"

    def feature_row(car):
        return ["?" if car[name] is None else car[name] for name in features]

    table = ezr.Tbl(
        [features + [target]]
        + [feature_row(car) + [car[target]] for car in train]
    )
    # Origin matters, but an origin mismatch should not outweigh a close
    # match on engine size and model year.
    feature_weights = [0.5, 2.0, 1.5, 0.15]
    predictions = []

    for car in test:
        query = feature_row(car)
        neighbors = []
        for row in table.rows:
            distance_squared = sum(
                weight * ezr.gap(column, query[column.at], row[column.at]) ** 2
                for column, weight in zip(table.x, feature_weights)
            )
            neighbors.append((distance_squared, row[-1]))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        cutoff = neighbors[min(8, len(neighbors) - 1)][0]
        weighted_mpg = total_weight = 0.0
        for distance_squared, mpg in neighbors:
            if distance_squared > cutoff:
                break
            weight = 1.0 / (0.02 + distance_squared)
            weighted_mpg += weight * mpg
            total_weight += weight

        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
