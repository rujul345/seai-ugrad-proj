from itertools import combinations
from math import comb

import ezr


def blame(train, car, direction):
    """Rank the car's input features by their contribution to MPG."""
    features = ("Clndrs", "Volume", "Model", "origin")
    reference = [row for row in train if row["car_id"] != car["car_id"]]
    if not reference:
        return {"features": []}

    rows = [list(features) + ["Mpg+"]]
    rows.extend([row[name] for name in features] + [row["Mpg+"]] for row in reference)
    table = ezr.Tbl(rows)
    root = ezr.tree(table, table.rows)
    query = [car[name] for name in features]

    def expected_mpg(node, known):
        if not node.kids:
            return sum(row[-1] for row in node.rows) / len(node.rows)
        if node.at in known:
            child = node.kids[0 if node.go(query) else 1]
            return expected_mpg(child, known)
        return sum(
            len(child.rows) * expected_mpg(child, known) for child in node.kids
        ) / len(node.rows)

    # Average each feature's effect over all orders of revealing the inputs.
    count = len(features)
    indices = range(count)
    subsets = [
        frozenset(group)
        for size in range(count + 1)
        for group in combinations(indices, size)
    ]
    predictions = {known: expected_mpg(root, known) for known in subsets}
    sign = 1 if direction == "good" else -1
    scores = {}
    for index, name in enumerate(features):
        contribution = sum(
            (predictions[known | {index}] - predictions[known])
            / (count * comb(count - 1, len(known)))
            for known in subsets
            if index not in known
        )
        if sign * contribution > 1e-9:
            scores[name] = sign * contribution

    return {"features": sorted(scores, key=scores.get, reverse=True)}
