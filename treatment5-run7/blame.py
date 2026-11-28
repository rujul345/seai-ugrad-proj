from statistics import mean

import ezr


def blame(train, car, direction):
    """Rank the car's input features by their contribution to the requested MPG direction."""
    if not train:
        return {"features": []}

    features = ["Clndrs", "Volume", "Model", "origin"]
    target = "Mpg+"
    table = ezr.Tbl(
        [features + [target]]
        + [[example[name] for name in features] + [example[target]] for example in train]
    )
    node = ezr.tree(table, table.rows)
    row = [car[name] for name in features]
    sign = -1 if direction == "poor" else 1
    contributions = [0.0] * len(features)
    mpg_at = len(features)
    parent_mpg = mean(example[mpg_at] for example in node.rows)

    # Attribute each change in expected MPG to the feature used at that split.
    while node.kids:
        child = node.kids[0 if node.go(row) else 1]
        child_mpg = mean(example[mpg_at] for example in child.rows)
        contributions[node.at] += sign * (child_mpg - parent_mpg)
        node, parent_mpg = child, child_mpg

    ranked = sorted(range(len(features)), key=lambda at: -contributions[at])
    return {"features": [features[at] for at in ranked if contributions[at] > 0]}
