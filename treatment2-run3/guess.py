import math


def guess(train, test):
    """Return one predicted MPG per test car, in test order.

    A prediction of at least 30.0 meets the fuel-efficiency requirement.
    """
    if not train:
        return {"mpg": [0.0 for _ in test]}

    examples = [
        (
            car["Clndrs"],
            math.log(car["Volume"]),
            car["Model"],
            car["origin"],
            car["Mpg+"],
        )
        for car in train
    ]

    predictions = []
    for car in test:
        cylinders = car["Clndrs"]
        log_volume = math.log(car["Volume"])
        year = car["Model"]
        origin = car["origin"]

        exact_matches = []
        neighbors = []
        for other_cylinders, other_volume, other_year, other_origin, mpg in examples:
            distance_squared = (
                ((log_volume - other_volume) / 0.25) ** 2
                + ((year - other_year) / 3.0) ** 2
                + ((cylinders - other_cylinders) / 4.0) ** 2
                + 0.25 * (origin != other_origin)
            )
            if distance_squared == 0.0:
                exact_matches.append(mpg)
            neighbors.append((distance_squared, mpg))

        if exact_matches:
            predictions.append(sum(exact_matches) / len(exact_matches))
            continue

        neighbors.sort(key=lambda neighbor: neighbor[0])
        cutoff = neighbors[min(11, len(neighbors) - 1)][0]
        weighted_mpg = 0.0
        total_weight = 0.0
        for distance_squared, mpg in neighbors:
            if distance_squared > cutoff:
                break
            weight = 1.0 / (distance_squared + 0.15)
            weighted_mpg += weight * mpg
            total_weight += weight

        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
