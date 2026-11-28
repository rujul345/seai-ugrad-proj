import ezr


def guess(train, test):
    """Return one predicted MPG per test car, in the same order as test."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0] * len(test)}

    features = ("Clndrs", "Volume", "Model", "origin")
    training_rows = [
        [car[name] for name in features] + [car["Mpg+"]]
        for car in train
    ]
    table = ezr.Tbl([[*features, "Mpg+"], *training_rows])
    mpg_index = len(features)
    predictions = []

    for car in test:
        row = ["?" if car[name] is None else car[name] for name in features]
        neighbors = sorted(
            (ezr.xdist(table, row, example), example[mpg_index])
            for example in table.rows
        )
        cutoff = neighbors[min(8, len(neighbors) - 1)][0]
        weighted_mpg = 0.0
        total_weight = 0.0

        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (distance ** 2 + 0.0025)
            weighted_mpg += weight * mpg
            total_weight += weight

        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
