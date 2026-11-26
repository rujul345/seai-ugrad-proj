import ezr


def blame(train, car, direction):
    """Rank the car's features by their contribution in the requested MPG direction."""
    features = ("Clndrs", "Volume", "Model", "origin")
    rows = [
        [example[name] for name in features] + [example["Mpg+"]]
        for example in train
        if example["car_id"] != car["car_id"]
    ]
    if not rows:
        return {"features": []}

    table = ezr.Tbl([[*features, "Mpg+"], *rows])
    node = ezr.tree(table, table.rows)
    query = [car[name] for name in features]

    contributions = [0.0] * len(features)
    while node.kids:
        child = node.kids[0 if node.go(query) else 1]
        # A larger distance from the MPG goal indicates poorer fuel economy.
        contributions[node.at] += child.mu - node.mu
        node = child

    sign = 1 if direction == "poor" else -1
    scores = [sign * contribution for contribution in contributions]
    ranked = sorted(range(len(features)), key=scores.__getitem__, reverse=True)
    return {"features": [features[index] for index in ranked if scores[index] > 1e-12]}
