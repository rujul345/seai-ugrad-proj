import ezr


def guess(train, test):
    """Return one predicted MPG per test car, in test order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    features = ["Clndrs", "Volume", "Model", "origin"]
    rows = [
        [car[name] for name in features] + [float(car["Mpg+"])]
        for car in train
    ]
    table = ezr.Tbl([features + ["Mpg+"], *rows])
    predictions = []

    for car in test:
        query = [
            car[name] if car.get(name) is not None else "?"
            for name in features
        ]
        neighbors = sorted(
            (ezr.xdist(table, query, row), row[-1]) for row in table.rows
        )

        exact = [mpg for distance, mpg in neighbors if distance == 0]
        if exact:
            predictions.append(sum(exact) / len(exact))
            continue

        # Include all ties at the eighth neighbor's distance.
        radius = neighbors[min(7, len(neighbors) - 1)][0]
        weighted_mpg = total_weight = 0.0
        for distance, mpg in neighbors:
            if distance > radius:
                break
            weight = (radius / distance) ** 2
            weighted_mpg += weight * mpg
            total_weight += weight
        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
