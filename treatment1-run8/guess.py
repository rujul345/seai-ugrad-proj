from math import exp, log


def guess(train, test):
    """Predict MPG for each test car in input order.

    A prediction of at least 30.0 meets the 30 MPG requirement.
    """
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    known = [
        (car["Clndrs"], log(car["Volume"]), car["Model"], car["origin"], car["Mpg+"])
        for car in train
    ]
    predictions = []

    for car in test:
        cylinders = car["Clndrs"]
        volume = log(car["Volume"])
        year = car["Model"]
        origin = car["origin"]

        neighbors = []
        for other_cylinders, other_volume, other_year, other_origin, mpg in known:
            distance = (
                ((volume - other_volume) / 0.20) ** 2
                + ((year - other_year) / 2.5) ** 2
                + ((cylinders - other_cylinders) / 2.0) ** 2
                + (0.75 if origin != other_origin else 0.0)
            )
            neighbors.append((distance, mpg))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        nearest = neighbors[:12]
        minimum_distance = nearest[0][0]
        bandwidth = max(1.0, nearest[-1][0] - minimum_distance)
        weighted_mpg = 0.0
        total_weight = 0.0

        for distance, mpg in nearest:
            weight = exp(-2.0 * (distance - minimum_distance) / bandwidth)
            weighted_mpg += weight * mpg
            total_weight += weight

        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
