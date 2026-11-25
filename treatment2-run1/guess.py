def guess(train, test):
    """Return one predicted MPG per test car, in the original test order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    # Engine displacement and model year carry most of the distance.
    numeric_features = (
        ("Volume", 1.0),
        ("Model", 0.7),
        ("Clndrs", 0.35),
    )
    scaled_features = []
    for column, weight in numeric_features:
        values = [car[column] for car in train]
        span = max(values) - min(values)
        if span:
            scaled_features.append((column, weight / span**2))

    predictions = []
    for car in test:
        neighbors = []
        for example in train:
            distance = sum(
                scale * (car[column] - example[column]) ** 2
                for column, scale in scaled_features
            )
            if car["origin"] != example["origin"]:
                distance += 0.025
            neighbors.append((distance, example["car_id"], example["Mpg+"]))

        neighbors.sort()
        weighted_mpg = 0.0
        total_weight = 0.0
        for distance, _, mpg in neighbors[:12]:
            weight = 1.0 / (distance + 0.005)
            weighted_mpg += weight * mpg
            total_weight += weight
        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
