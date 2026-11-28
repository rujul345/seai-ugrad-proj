import ezr


def blame(train, car, direction):
    """Rank the car's input features by their contribution to the requested MPG direction."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    names = [*features, "Mpg+"]
    table = ezr.Tbl([names, *[[known[name] for name in names] for known in train]])
    row = [car[name] for name in features]
    node = ezr.tree(table, table.rows)
    contributions = [0.0] * len(features)

    # With MPG as the sole goal, smaller goal distance means better MPG.
    sign = 1 if direction == "poor" else -1
    while node.kids:
        child = node.kids[0 if node.go(row) else 1]
        contributions[node.at] += sign * (child.mu - node.mu)
        node = child

    ranked = sorted(range(len(features)), key=lambda at: -contributions[at])
    return {"features": [features[at] for at in ranked if contributions[at] > 1e-12]}
