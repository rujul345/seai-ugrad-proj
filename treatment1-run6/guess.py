import math


def guess(train, test):
    """Return one predicted MPG per test car in the original order.

    A predicted MPG of at least 30.0 meets the fuel-efficiency requirement.
    """
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    # Compare engine sizes by ratio and model years by absolute difference.
    # Cylinder count and origin also help distinguish otherwise similar cars.
    def features(car):
        return (
            math.log(car["Volume"]),
            car["Model"],
            car["Clndrs"],
            car["origin"],
        )

    training = [(features(car), car["Mpg+"]) for car in train]
    predictions = []

    for car in test:
        volume, year, cylinders, origin = features(car)
        neighbors = []
        for (other_volume, other_year, other_cylinders, other_origin), mpg in training:
            distance = (
                ((volume - other_volume) / 0.25) ** 2
                + ((year - other_year) / 3.0) ** 2
                + 0.75 * (cylinders != other_cylinders)
                + 0.5 * (origin != other_origin)
            )
            neighbors.append((distance, mpg))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        # Expand the bandwidth when comparable cars are scarce, and include
        # every car tied at the cutoff so row order cannot break distance ties.
        cutoff = neighbors[min(11, len(neighbors) - 1)][0]
        bandwidth = max(0.25, cutoff)
        weighted_mpg = 0.0
        total_weight = 0.0
        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = math.exp(-2.0 * distance / bandwidth)
            weighted_mpg += weight * mpg
            total_weight += weight
        predictions.append(weighted_mpg / total_weight)

    return {"mpg": predictions}
