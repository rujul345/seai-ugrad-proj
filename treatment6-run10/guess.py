from itertools import chain

import ezr


def guess(train, test):
    """Return one predicted MPG as a float per test car, in test order."""
    if not train:
        return {"mpg": [0.0 for _ in test]}

    features = ["Clndrs", "Volume", "Model", "origin"]
    rows = ([car[name] for name in features] + [car["Mpg+"]] for car in train)
    table = ezr.Tbl(chain([features + ["Mpg+"]], rows))
    neighbor_count = min(7, len(table.rows))

    predictions = []
    for car in test:
        query = [car[name] if car[name] is not None else "?" for name in features]
        neighbors = sorted(
            (ezr.xdist(table, query, row), row[-1]) for row in table.rows
        )
        cutoff = neighbors[neighbor_count - 1][0]
        weighted_mpg = total_weight = 0.0
        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (distance * distance + 0.03 ** 2)
            weighted_mpg += weight * mpg
            total_weight += weight
        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
