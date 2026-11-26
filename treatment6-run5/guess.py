import ezr


def guess(train, test):
    """train: cars, all columns known. test: cars, features only. Return
    {"mpg": [...]}: one predicted Mpg (a float) per test car, in the same
    order as test."""
    if not train:
        return {"mpg": [0.0 for _ in test]}

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_weights = (0.5, 1.0, 1.0, 0.1)
    rows = [[car[name] for name in features] + [car["Mpg+"]] for car in train]
    table = ezr.Tbl([[*features, "Mpg+"], *rows])
    predictions = []

    for car in test:
        query = [car[name] if car[name] is not None else "?" for name in features]
        neighbors = []
        for row in table.rows:
            distance_squared = sum(
                weight * ezr.gap(col, query[col.at], row[col.at]) ** 2
                for col, weight in zip(table.x, feature_weights)
            )
            neighbors.append((distance_squared, row[-1]))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        # Keep all ties at the cutoff so training order cannot affect selection.
        cutoff = neighbors[min(8, len(neighbors)) - 1][0]
        weighted_mpg = total_weight = 0.0
        for distance_squared, mpg in neighbors:
            if distance_squared > cutoff:
                break
            weight = 1.0 / (distance_squared + 0.0025)
            weighted_mpg += weight * mpg
            total_weight += weight

        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
