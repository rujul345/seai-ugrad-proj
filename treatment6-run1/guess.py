from itertools import chain

import ezr


def guess(train, test):
    """Return one predicted MPG per test car, in the same order as test."""
    features = ("Clndrs", "Volume", "Model", "origin")
    mpg_index = len(features)

    def feature_row(car):
        return [car[name] if car[name] is not None else "?" for name in features]

    rows = (feature_row(car) + [car["Mpg+"]] for car in train)
    table = ezr.Tbl(chain([(*features, "Mpg+")], rows))
    if not table.rows:
        return {"mpg": [0.0 for _ in test]}

    predictions = []
    for car in test:
        row = feature_row(car)
        neighbors = sorted(
            (ezr.xdist(table, row, known), known[mpg_index])
            for known in table.rows
        )
        exact = [mpg for distance, mpg in neighbors if distance == 0]
        if exact:
            predictions.append(sum(exact) / len(exact))
            continue

        # Include all neighbors tied at the cutoff.
        cutoff = neighbors[min(7, len(neighbors)) - 1][0]
        weighted_sum = total_weight = 0.0
        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (distance + 0.05) ** 2
            weighted_sum += weight * mpg
            total_weight += weight
        predictions.append(weighted_sum / total_weight)

    return {"mpg": predictions}
