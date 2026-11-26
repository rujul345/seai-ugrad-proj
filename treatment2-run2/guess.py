import math


def guess(train, test):
    """train: cars, all columns known. test: cars, features only. Return
    {"mpg": [...]}: one predicted Mpg (a float) per test car, in the same
    order as test."""
    if not train:
        return {"mpg": [0.0 for _ in test]}

    known = [
        (car["Clndrs"], math.log(car["Volume"]), car["Model"],
         car["origin"], car["Mpg+"])
        for car in train
    ]
    predictions = []
    for car in test:
        cylinders = car["Clndrs"]
        log_volume = math.log(car["Volume"])
        year = car["Model"]
        origin = car["origin"]

        neighbors = []
        for other_cylinders, other_volume, other_year, other_origin, mpg in known:
            distance = (
                ((log_volume - other_volume) / 0.25) ** 2
                + ((year - other_year) / 2.5) ** 2
                + ((cylinders - other_cylinders) / 2.0) ** 2
                + 0.5 * (origin != other_origin)
            )
            neighbors.append((distance, mpg))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        nearest = neighbors[:16]
        bandwidth = max(0.25, nearest[len(nearest) // 2][0])
        closest_distance = nearest[0][0]
        total_weight = 0.0
        weighted_mpg = 0.0
        for distance, mpg in nearest:
            weight = math.exp(-(distance - closest_distance) / bandwidth)
            total_weight += weight
            weighted_mpg += weight * mpg

        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
