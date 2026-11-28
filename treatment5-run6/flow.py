import ezr


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car meets the minimum MPG requirement."""
    features = ("Clndrs", "Volume", "Model", "origin")
    feature_weights = (0.6, 2.0, 1.5, 0.15)
    names = [*features, "Mpg+"]
    table = ezr.Tbl([names] + [[car[name] for name in names] for car in train])
    average_mpg = ezr.mid(table.y[0])
    decisions = []

    for car in incoming:
        observed = [
            (col, car[name], weight)
            for col, name, weight in zip(table.x, features, feature_weights)
            if car[name] is not None
        ]
        prediction = average_mpg

        if observed and table.rows:
            neighbors = []
            for row in table.rows:
                distance_squared = sum(
                    weight * ezr.gap(col, value, row[col.at]) ** 2
                    for col, value, weight in observed
                )
                neighbors.append((distance_squared, row[-1]))

            neighbors.sort(key=lambda neighbor: neighbor[0])
            cutoff = neighbors[min(11, len(neighbors) - 1)][0]
            weighted_mpg = 0.0
            total_weight = 0.0
            for distance_squared, mpg in neighbors:
                if distance_squared > cutoff:
                    break
                weight = 1.0 / (0.025 + distance_squared)
                weighted_mpg += weight * mpg
                total_weight += weight
            prediction = weighted_mpg / total_weight

        decisions.append("reject" if prediction < threshold else "accept")

    return {"decisions": decisions}
