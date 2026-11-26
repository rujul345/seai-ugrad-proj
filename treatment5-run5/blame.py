import ezr


def blame(train, car, direction):
    """Rank this car's features by their contribution to the requested MPG direction."""
    if not train:
        return {"features": []}

    features = ["Clndrs", "Volume", "Model", "origin"]

    def feature_row(vehicle):
        return [
            vehicle[name] if vehicle[name] is not None else "?"
            for name in features
        ]

    table = ezr.Tbl(
        [features + ["Mpg+"]]
        + [feature_row(vehicle) + [vehicle["Mpg+"]] for vehicle in train]
    )
    node = ezr.tree(table, table.rows)
    row = feature_row(car)
    contributions = [0.0] * len(features)

    # With MPG as the only goal, a lower node score means better mileage.
    while node.kids:
        child = node.kids[0 if node.go(row) else 1]
        contributions[node.at] += node.mu - child.mu
        node = child

    sign = 1 if direction == "good" else -1
    scores = [sign * contribution for contribution in contributions]
    ranked = sorted(range(len(features)), key=scores.__getitem__, reverse=True)
    return {"features": [features[index] for index in ranked if scores[index] > 1e-12]}
