import ezr


def flow(train, incoming, threshold=30):
    """Predict MPG and decide whether each car meets the buyer's minimum."""
    features = ("Clndrs", "Volume", "Model", "origin")
    feature_weights = (0.5, 2.0, 1.5, 0.25)
    table = ezr.Tbl([
        [*features, "Mpg+"],
        *[[*(car[name] for name in features), car["Mpg+"]] for car in train],
    ])

    decisions = []
    for car in incoming:
        predicted_mpg = 0.0
        if table.rows:
            values = [car[name] for name in features]
            values = ["?" if value is None else value for value in values]
            neighbors = []
            for row in table.rows:
                distance_squared = sum(
                    weight * ezr.gap(column, value, row[column.at]) ** 2
                    for column, value, weight in zip(
                        table.x, values, feature_weights
                    )
                )
                neighbors.append((distance_squared, row[-1]))

            neighbors.sort(key=lambda neighbor: neighbor[0])
            # Include every car tied at the ninth neighbor's distance.
            cutoff = neighbors[min(8, len(neighbors) - 1)][0]
            weighted_mpg = total_weight = 0.0
            for distance_squared, mpg in neighbors:
                if distance_squared > cutoff:
                    break
                weight = 1.0 / (0.01 + distance_squared)
                weighted_mpg += weight * mpg
                total_weight += weight
            predicted_mpg = weighted_mpg / total_weight

        decisions.append("reject" if predicted_mpg < threshold else "accept")

    return {"decisions": decisions}
