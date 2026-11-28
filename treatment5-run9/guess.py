import ezr


def guess(train, test):
    """Return one predicted MPG per test car, in the same order as test."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_weights = (0.5, 2.0, 1.0, 0.1)

    def feature_row(car):
        return ["?" if car[name] is None else car[name] for name in features]

    table = ezr.Tbl([list(features) + ["Mpg+"], *[
        feature_row(car) + [car["Mpg+"]] for car in train
    ]])

    predictions = []
    for car in test:
        row = feature_row(car)
        neighbors = sorted(
            (
                sum(
                    weight * ezr.gap(col, row[col.at], known[col.at]) ** 2
                    for col, weight in zip(table.x, feature_weights)
                ),
                known[-1],
            )
            for known in table.rows
        )

        # Include all cars tied at the neighborhood boundary.
        cutoff = neighbors[min(11, len(neighbors) - 1)][0]
        weighted_mpg = total_weight = 0.0
        for distance_squared, mpg in neighbors:
            if distance_squared > cutoff:
                break
            weight = 1.0 / (distance_squared + 0.0025)
            weighted_mpg += weight * mpg
            total_weight += weight

        # A predicted MPG of 30.0 or higher meets the requirement.
        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
