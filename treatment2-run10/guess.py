from math import log1p


def guess(train, test):
    """Return one predicted MPG per test car, in test order."""
    if not train:
        return {"mpg": [30.0 for _ in test]}

    def features(car):
        volume = car["Volume"]
        return (
            None if volume is None else log1p(volume),
            car["Model"],
            car["Clndrs"],
            car["origin"],
        )

    examples = [(features(car), float(car["Mpg+"])) for car in train]
    fallback = sum(mpg for _, mpg in examples) / len(examples)

    # Engine size and model year carry most of the distance weight.
    # Cylinder count also reflects engine size, so give it less weight.
    scales = (0.45, 6.0, 8.0)

    def distance(query, known):
        total = 0.0
        for left, right, scale in zip(query, known, scales):
            if left is not None:
                total += 1.0 if right is None else ((left - right) / scale) ** 2
        if query[3] is not None and query[3] != known[3]:
            total += 0.16
        return total

    predictions = []
    for car in test:
        query = features(car)
        if all(value is None for value in query):
            predictions.append(fallback)
            continue

        neighbors = [(distance(query, known), mpg) for known, mpg in examples]
        neighbors.sort(key=lambda neighbor: neighbor[0])
        cutoff = neighbors[min(8, len(neighbors) - 1)][0]
        weighted_sum = 0.0
        weight_sum = 0.0
        for squared_distance, mpg in neighbors:
            if squared_distance > cutoff:
                break
            weight = 1.0 / (squared_distance + 0.04)
            weighted_sum += weight * mpg
            weight_sum += weight

        # A prediction of at least 30.0 meets the fuel-efficiency requirement.
        predictions.append(weighted_sum / weight_sum)

    return {"mpg": predictions}
