import ezr


def guess(train, test):
    """Predict one float MPG per test car, in input order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    features = ("Clndrs", "Volume", "Model", "origin")

    def feature_row(car):
        return [car[name] if car[name] is not None else "?" for name in features]

    rows = [list(features) + ["Mpg+"]]
    rows.extend(feature_row(car) + [car["Mpg+"]] for car in train)
    table = ezr.Tbl(rows)
    neighbor_count = min(9, len(table.rows))
    predictions = []

    for car in test:
        row = feature_row(car)
        neighbors = [(ezr.xdist(table, row, known), known[-1]) for known in table.rows]
        neighbors.sort(key=lambda neighbor: neighbor[0])
        cutoff = neighbors[neighbor_count - 1][0]

        weighted_mpg = total_weight = 0.0
        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (0.05 ** 2 + distance ** 2)
            weighted_mpg += weight * mpg
            total_weight += weight

        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
