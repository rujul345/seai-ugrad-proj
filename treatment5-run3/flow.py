import ezr


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car is expected to meet the MPG threshold."""
    decisions = []
    if not train:
        decision = "reject" if 0.0 < threshold else "accept"
        for _ in incoming:
            decisions.append(decision)
        return {"decisions": decisions}

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_weights = (0.35, 1.2, 0.9, 0.25)
    table = ezr.Tbl([
        [*features, "Mpg+"],
        *[[car[name] for name in features] + [car["Mpg+"]] for car in train],
    ])
    boundary = min(7, len(table.rows) - 1)

    for car in incoming:
        query = ["?" if car[name] is None else car[name] for name in features]
        neighbors = []
        for row in table.rows:
            distance_squared = sum(
                weight * ezr.gap(col, query[col.at], row[col.at]) ** 2
                for col, weight in zip(table.x, feature_weights)
            )
            neighbors.append((distance_squared, row[-1]))
        neighbors.sort(key=lambda neighbor: neighbor[0])

        cutoff = neighbors[boundary][0]
        # A weighted mean falls below the threshold when its weighted
        # deviations sum to a negative value. Include ties at the cutoff.
        margin = 0.0
        for distance_squared, mpg in neighbors:
            if distance_squared > cutoff:
                break
            margin += (mpg - threshold) / (0.01 + distance_squared)
        decisions.append("reject" if margin < 0 else "accept")

    return {"decisions": decisions}
