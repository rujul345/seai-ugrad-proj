from math import sqrt


def guess(train, test):
    """Return one float MPG prediction per test car, in input order."""
    if not train:
        return {"mpg": [0.0 for _ in test]}

    numeric_features = []
    for name, weight in (("Clndrs", 0.5), ("Volume", 3.0), ("Model", 1.5)):
        values = [car[name] for car in train if car[name] is not None]
        if values:
            span = max(values) - min(values)
            if span:
                numeric_features.append((name, weight, span))

    def distance(query, car):
        total = 0.0
        compared = 0.0
        for name, weight, span in numeric_features:
            left, right = query[name], car[name]
            if left is not None and right is not None:
                total += weight * ((left - right) / span) ** 2
                compared += weight

        if query["origin"] is not None and car["origin"] is not None:
            weight = 0.15
            total += weight * (query["origin"] != car["origin"])
            compared += weight

        return sqrt(total / compared) if compared else float("inf")

    mean_mpg = sum(car["Mpg+"] for car in train) / len(train)
    predictions = []
    for query in test:
        neighbors = sorted(
            ((distance(query, car), car["Mpg+"]) for car in train),
            key=lambda pair: pair[0],
        )
        if neighbors[0][0] == float("inf"):
            predictions.append(mean_mpg)
            continue

        weighted_mpg = 0.0
        total_weight = 0.0
        for gap, mpg in neighbors[:12]:
            weight = 1.0 / (gap + 0.03) ** 2
            weighted_mpg += weight * mpg
            total_weight += weight
        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
