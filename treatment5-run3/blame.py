import ezr


def blame(train, car, direction):
    """Rank the car's input features by their contribution to good or poor MPG."""
    if not train:
        return {"features": []}

    features = ["Clndrs", "Volume", "Model", "origin"]
    table = ezr.Tbl([
        [*features, "Mpg+"],
        *[[row[name] for name in features] + [row["Mpg+"]] for row in train],
    ])
    query = [car[name] for name in features]
    node = ezr.tree(table, table.rows)
    contributions = [0.0] * len(features)

    # With MPG as the sole goal, lower goal distance means better MPG.
    sign = 1 if direction == "poor" else -1
    while node.kids:
        child = node.kids[0 if node.go(query) else 1]
        contributions[node.at] += sign * (child.mu - node.mu)
        node = child

    ranked = sorted(range(len(features)), key=lambda at: -contributions[at])
    return {"features": [features[at] for at in ranked if contributions[at] > 0]}
