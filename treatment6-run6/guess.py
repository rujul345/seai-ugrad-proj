import ezr


def guess(train, test):
    """Predict MPG in test order. A prediction of 30 or more meets the requirement."""
    if not train:
        return {"mpg": [0.0 for _ in test]}

    features = ["Clndrs", "Volume", "Model", "origin"]
    rows = [[car[name] for name in features] for car in train]
    table = ezr.Tbl([features, *rows])
    ratings = [car["Mpg+"] for car in train]
    feature_weights = (0.5, 2.0, 1.0, 0.1)
    predictions = []

    for car in test:
        query = ["?" if car[name] is None else car[name] for name in features]
        neighbors = []
        for row, mpg in zip(table.rows, ratings):
            distance_squared = sum(
                weight * ezr.gap(column, query[column.at], row[column.at]) ** 2
                for column, weight in zip(table.x, feature_weights)
            )
            neighbors.append((distance_squared, mpg))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        exact_ratings = [mpg for distance, mpg in neighbors if distance == 0]
        if exact_ratings:
            predictions.append(sum(exact_ratings) / len(exact_ratings))
            continue

        weighted_mpg = total_weight = 0.0
        for distance, mpg in neighbors[:7]:
            weight = 1.0 / (distance + 0.0025)
            weighted_mpg += weight * mpg
            total_weight += weight
        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
