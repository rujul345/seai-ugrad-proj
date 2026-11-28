import ezr


def blame(train, car, direction):
    """Rank the features whose tree splits support the requested MPG direction."""
    if not train:
        return {"features": []}

    features = ("Clndrs", "Volume", "Model", "origin")
    table = ezr.Tbl([
        [*features, "Mpg+"],
        *[[*(example[name] for name in features), example["Mpg+"]]
          for example in train],
    ])
    row = ["?" if car[name] is None else car[name] for name in features]
    node = ezr.tree(table, table.rows)

    # With MPG as the sole goal, a lower goal distance means higher MPG.
    sign = 1 if direction == "poor" else -1
    contributions = [0.0] * len(features)
    while node.kids:
        child = node.kids[0 if node.go(row) else 1]
        contributions[node.at] += sign * (child.mu - node.mu)
        node = child

    ranked = sorted(range(len(features)), key=contributions.__getitem__,
                    reverse=True)
    return {"features": [features[at] for at in ranked
                         if contributions[at] > 1e-12]}
