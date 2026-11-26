def guess(train, test):
    """Return one float MPG prediction per test car, in test order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0] * len(test)}

    numeric = []
    for name, weight in (("Clndrs", 0.5), ("Volume", 2.0), ("Model", 2.0)):
        low = min(car[name] for car in train)
        high = max(car[name] for car in train)
        if high > low:
            numeric.append((name, weight / (high - low) ** 2))

    neighbor_count = min(9, len(train))
    predictions = []
    for car in test:
        neighbors = []
        for example in train:
            distance_squared = 0.05 * (car["origin"] != example["origin"])
            for name, scale in numeric:
                value = car.get(name)
                if value is not None:
                    distance_squared += scale * (value - example[name]) ** 2
            neighbors.append((distance_squared, example["Mpg+"]))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        # Keep all neighbors tied at the cutoff so training order has no effect.
        cutoff = neighbors[neighbor_count - 1][0]
        weighted_mpg = 0.0
        total_weight = 0.0
        for distance_squared, mpg in neighbors:
            if distance_squared > cutoff:
                break
            weight = 1.0 / (distance_squared + 0.0025)
            weighted_mpg += weight * mpg
            total_weight += weight

        # A prediction of at least 30.0 meets the fuel-efficiency requirement.
        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
