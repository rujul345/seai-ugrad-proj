from math import log, sqrt


def guess(train, test):
    """Return {"mpg": [...]} with one float prediction per test car."""
    if not train:
        return {"mpg": [30.0 for _ in test]}

    columns = ("Volume", "Model", "Clndrs", "origin")
    weights = (3.0, 1.0, 0.75, 0.5)

    def features(car):
        values = [car.get(column) for column in columns]
        if values[0] is not None:
            values[0] = log(1.0 + values[0])
        return values

    examples = [(features(car), car["Mpg+"]) for car in train]
    spans = []
    for index in range(3):
        values = [row[index] for row, _ in examples]
        spans.append(max(values) - min(values) or 1.0)

    average = sum(mpg for _, mpg in examples) / len(examples)
    neighbor_count = min(len(examples), max(5, round(sqrt(len(examples)) / 2)))
    predictions = []

    for car in test:
        query = features(car)
        if all(value is None for value in query):
            predictions.append(float(average))
            continue

        neighbors = []
        for row, mpg in examples:
            distance = 0.0
            for index, value in enumerate(query):
                if value is None:
                    continue
                if index == 3:
                    gap = float(value != row[index])
                else:
                    gap = (value - row[index]) / spans[index]
                distance += weights[index] * gap * gap
            neighbors.append((distance, mpg))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        radius = neighbors[neighbor_count - 1][0]
        smoothing = max(radius / 4.0, 0.0001)
        weighted_mpg = 0.0
        total_weight = 0.0
        for distance, mpg in neighbors:
            if distance > radius:
                break
            weight = 1.0 / (distance + smoothing)
            weighted_mpg += weight * mpg
            total_weight += weight

        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
