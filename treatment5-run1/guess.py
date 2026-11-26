import ezr


def guess(train, test):
    """Return one predicted MPG per test car, in the original order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    numeric = ("Volume", "Model", "Clndrs")
    columns = [ezr.adds((car[name] for car in train), ezr.Num(name))
               for name in numeric]

    def features(car):
        return tuple(ezr.norm(col, car[col.txt]) for col in columns)

    examples = [
        (features(car), car["origin"], car["car_id"], car["Mpg+"])
        for car in train
    ]
    predictions = []
    for car in test:
        volume, year, cylinders = features(car)
        origin = car["origin"]
        neighbors = []
        for (other_volume, other_year, other_cylinders), other_origin, car_id, mpg in examples:
            distance = (
                2.0 * (volume - other_volume) ** 2
                + (year - other_year) ** 2
                + 0.5 * (cylinders - other_cylinders) ** 2
                + 0.04 * (origin != other_origin)
            )
            neighbors.append((distance, car_id, mpg))

        weighted_mpg = total_weight = 0.0
        for distance, _, mpg in sorted(neighbors)[:12]:
            weight = 1.0 / (0.005 + distance)
            weighted_mpg += weight * mpg
            total_weight += weight
        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
