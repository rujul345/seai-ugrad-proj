import ezr


def guess(train, test):
    """Return one predicted MPG per test car, in the original test order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0] * len(test)}

    features = ("Clndrs", "Volume", "Model", "origin")
    rows = [[car[name] for name in features] + [car["Mpg+"]] for car in train]
    table = ezr.Tbl([[*features, "Mpg+"], *rows])

    # Scale numeric differences using the training set. Treat origin as a category.
    cylinders, volume, year = (ezr.div(col) or 1.0 for col in table.x[:3])

    predictions = []
    for car in test:
        clndrs, size, model, origin = (car[name] for name in features)
        neighbors = []
        for row in table.rows:
            distance = (
                0.25 * ((clndrs - row[0]) / cylinders) ** 2
                + ((size - row[1]) / volume) ** 2
                + ((model - row[2]) / year) ** 2
                + 0.35 * (origin != row[3])
            )
            neighbors.append((distance, row[-1]))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        # Include every neighbor tied at the cutoff.
        cutoff = neighbors[min(7, len(neighbors)) - 1][0]
        total = weight_sum = 0.0
        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (0.05 + distance)
            total += weight * mpg
            weight_sum += weight
        predictions.append(total / weight_sum)

    return {"mpg": predictions}
