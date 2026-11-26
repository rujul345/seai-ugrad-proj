import ezr


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car meets the buyer's minimum MPG."""
    features = ("Clndrs", "Volume", "Model", "origin")
    rows = [
        [car[name] for name in features] + [car["Mpg+"]]
        for car in train
    ]
    table = ezr.Tbl([[*features, "Mpg+"], *rows])
    scales = [ezr.div(col) or 1.0 for col in table.x[:3]]
    numeric_features = list(zip(features[:3], scales, (0.25, 1.0, 1.0)))
    decisions = []

    for car in incoming:
        if not table.rows:
            decisions.append("reject" if 0.0 < threshold else "accept")
            continue

        observed = [
            (index, car[name], scale, weight)
            for index, (name, scale, weight) in enumerate(numeric_features)
            if car[name] is not None
        ]
        origin = car["origin"]
        neighbors = []
        for row in table.rows:
            distance = sum(
                weight * ((value - row[index]) / scale) ** 2
                for index, value, scale, weight in observed
            )
            if origin is not None and origin != row[3]:
                distance += 0.35
            neighbors.append((distance, row[4]))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        cutoff = neighbors[min(7, len(neighbors)) - 1][0]
        accept_weight = reject_weight = 0.0
        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (0.05 + distance)
            if mpg < threshold:
                reject_weight += weight
            else:
                accept_weight += weight
        decisions.append("reject" if reject_weight > accept_weight else "accept")

    return {"decisions": decisions}
