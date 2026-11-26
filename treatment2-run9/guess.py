def guess(train, test):
    """Return one predicted MPG per test car, in test order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0] * len(test)}

    features = (
        ("Volume", 2.0),
        ("Model", 1.0),
        ("Clndrs", 0.5),
    )
    scales = []
    for name, weight in features:
        values = [car[name] for car in train if car[name] is not None]
        if values:
            span = max(values) - min(values)
            if span > 0:
                scales.append((name, weight / span ** 2))

    mean_mpg = sum(car["Mpg+"] for car in train) / len(train)
    neighbor_count = min(15, max(3, round(len(train) ** 0.5)))
    predictions = []

    for car in test:
        neighbors = []
        for known in train:
            distance = 0.0
            compared = False
            for name, scale in scales:
                value, reference = car[name], known[name]
                if value is not None and reference is not None:
                    distance += scale * (value - reference) ** 2
                    compared = True

            origin, reference_origin = car["origin"], known["origin"]
            if origin is not None and reference_origin is not None:
                distance += 0.04 * (origin != reference_origin)
                compared = True

            if compared:
                neighbors.append((distance, known["Mpg+"]))

        if not neighbors:
            predictions.append(mean_mpg)
            continue

        neighbors.sort(key=lambda entry: entry[0])
        cutoff = neighbors[min(neighbor_count, len(neighbors)) - 1][0]
        weighted_mpg = 0.0
        total_weight = 0.0
        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (distance + 0.008)
            weighted_mpg += weight * mpg
            total_weight += weight

        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
