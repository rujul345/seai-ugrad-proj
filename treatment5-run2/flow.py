import ezr


def flow(train, incoming, threshold=30):
    """Predict each arriving car's MPG and compare it with the buyer's minimum."""
    features = ["Clndrs", "Volume", "Model", "origin"]
    feature_weights = [0.5, 2.0, 1.5, 0.15]

    def feature_row(car):
        return ["?" if car[name] is None else car[name] for name in features]

    table = ezr.Tbl(
        [features + ["Mpg+"]]
        + [feature_row(car) + [car["Mpg+"]] for car in train]
    )

    decisions = []
    for car in incoming:
        predicted_mpg = 0.0
        if table.rows:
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
            predicted_mpg = weighted_mpg / total_weight

        decisions.append("reject" if predicted_mpg < threshold else "accept")

    return {"decisions": decisions}
