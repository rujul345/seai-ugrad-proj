from math import exp, log


def guess(train, test):
    """Return one predicted MPG per test car, in input order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [30.0] * len(test)}

    def features(car):
        return (
            car["Clndrs"],
            log(car["Volume"]),
            car["Model"],
            car["origin"],
        )

    examples = [(features(car), car["Mpg+"]) for car in train]
    neighbor_count = min(12, len(examples))
    predictions = []

    for car in test:
        cylinders, log_volume, year, origin = features(car)
        neighbors = []
        for (other_cylinders, other_volume, other_year, other_origin), mpg in examples:
            distance = (
                ((log_volume - other_volume) / 0.25) ** 2
                + ((year - other_year) / 3.0) ** 2
                + ((cylinders - other_cylinders) / 2.0) ** 2
                + 0.35 * (origin != other_origin)
            )
            neighbors.append((distance, mpg))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        bandwidth = max(0.2, neighbors[neighbor_count - 1][0])
        cutoff = bandwidth * 4.0
        weighted_mpg = 0.0
        total_weight = 0.0
        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = exp(-2.0 * distance / bandwidth)
            weighted_mpg += weight * mpg
            total_weight += weight

        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
