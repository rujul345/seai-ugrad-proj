def guess(train, test):
    """Return {"mpg": [...]} with one float prediction per test car."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    numeric = ("Clndrs", "Volume", "Model")
    scales = {}
    for column in numeric:
        values = [car[column] for car in train if car[column] is not None]
        scales[column] = (max(values) - min(values) or 1.0) if values else 1.0

    def distance_squared(car, known):
        total = 0.0
        for column in numeric:
            value, reference = car[column], known[column]
            if value is not None and reference is not None:
                total += ((value - reference) / scales[column]) ** 2

        origin, reference_origin = car["origin"], known["origin"]
        if origin is not None and reference_origin is not None:
            if origin != reference_origin:
                total += 0.04
        return total

    predictions = []
    for car in test:
        neighbors = sorted(
            (distance_squared(car, known), float(known["Mpg+"]))
            for known in train
        )
        cutoff = neighbors[min(11, len(neighbors) - 1)][0]
        weighted_mpg = 0.0
        total_weight = 0.0
        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (distance + 0.005)
            weighted_mpg += weight * mpg
            total_weight += weight
        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
