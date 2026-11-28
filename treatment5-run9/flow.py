import ezr


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car is expected to meet the MPG minimum."""
    features = ("Clndrs", "Volume", "Model", "origin")
    feature_weights = (0.5, 2.0, 1.0, 0.1)

    def feature_row(car):
        return ["?" if car[name] is None else car[name] for name in features]

    table = ezr.Tbl([
        list(features) + ["Mpg+"],
        *(feature_row(car) + [car["Mpg+"]] for car in train),
    ])

    decisions = []
    for car in incoming:
        if not table.rows:
            decisions.append("reject" if 0.0 < threshold else "accept")
            continue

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

        # Include all cars tied with the twelfth nearest neighbor.
        cutoff = neighbors[min(11, len(neighbors) - 1)][0]
        margin = 0.0
        for distance_squared, mpg in neighbors:
            if distance_squared > cutoff:
                break
            margin += (mpg - threshold) / (distance_squared + 0.0025)

        decisions.append("reject" if margin < 0 else "accept")

    return {"decisions": decisions}
