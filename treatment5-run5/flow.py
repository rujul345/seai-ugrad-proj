import ezr


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car is likely to meet the MPG threshold."""
    features = ["Clndrs", "Volume", "Model", "origin"]
    feature_weights = (0.5, 2.0, 1.0, 0.08)

    def feature_row(car):
        return [car[name] if car[name] is not None else "?" for name in features]

    table = ezr.Tbl([features + ["Mpg+"]] + [
        feature_row(car) + [car["Mpg+"]] for car in train
    ])
    decisions = []

    for car in incoming:
        predicted_mpg = 30.0
        if table.rows:
            row = feature_row(car)
            neighbors = []
            for example in table.rows:
                distance_squared = sum(
                    weight * ezr.gap(col, row[col.at], example[col.at]) ** 2
                    for col, weight in zip(table.x, feature_weights)
                )
                neighbors.append((distance_squared, example[-1]))

            neighbors.sort(key=lambda neighbor: neighbor[0])
            cutoff = neighbors[min(7, len(neighbors) - 1)][0]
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
