import ezr


def guess(train, test):
    """Predict MPG in test order. A prediction of 30.0 or higher meets the requirement."""
    if not train:
        return {"mpg": [0.0 for _ in test]}

    features = ["Clndrs", "Volume", "Model", "origin"]

    def feature_row(car):
        return ["?" if car[name] is None else car[name] for name in features]

    table = ezr.Tbl([
        features + ["Mpg+"],
        *(feature_row(car) + [car["Mpg+"]] for car in train),
    ])
    feature_weights = [0.5, 1.0, 1.0, 0.05]

    predictions = []
    for car in test:
        query = feature_row(car)
        neighbors = []
        for row in table.rows:
            distance_squared = sum(
                weight * ezr.gap(col, query[col.at], row[col.at]) ** 2
                for col, weight in zip(table.x, feature_weights)
                if query[col.at] != "?"
            )
            neighbors.append((distance_squared, row[-1]))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        cutoff = neighbors[min(7, len(neighbors) - 1)][0]
        total_weight = 0.0
        weighted_mpg = 0.0
        for distance_squared, mpg in neighbors:
            if distance_squared > cutoff:
                break
            weight = 1.0 / (0.01 + distance_squared)
            total_weight += weight
            weighted_mpg += weight * mpg
        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
