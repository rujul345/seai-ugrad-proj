import ezr


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car is predicted to meet the MPG threshold."""
    features = ["Clndrs", "Volume", "Model", "origin"]

    def feature_row(car):
        return ["?" if car[name] is None else car[name] for name in features]

    table = ezr.Tbl([features])
    ratings = []
    for car in train:
        ezr.addRow(table, feature_row(car))
        ratings.append(car["Mpg+"])

    neighbor_count = min(7, len(ratings))
    decisions = []

    for car in incoming:
        predicted_mpg = 0.0
        if neighbor_count:
            row = feature_row(car)
            neighbors = sorted(
                (
                    (ezr.xdist(table, row, other), mpg)
                    for other, mpg in zip(table.rows, ratings)
                ),
                key=lambda neighbor: neighbor[0],
            )
            cutoff = neighbors[neighbor_count - 1][0]
            weighted_mpg = total_weight = 0.0

            # Include all neighbors tied at the cutoff.
            for distance, mpg in neighbors:
                if distance > cutoff:
                    break
                weight = 1.0 / (distance * distance + 0.05 ** 2)
                weighted_mpg += weight * mpg
                total_weight += weight

            predicted_mpg = weighted_mpg / total_weight

        decisions.append("reject" if predicted_mpg < threshold else "accept")

    return {"decisions": decisions}
