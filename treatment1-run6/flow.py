from math import exp, log


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car is likely to meet the MPG threshold."""
    training = [
        (log(car["Volume"]), car["Model"], car["Clndrs"], car["origin"], car["Mpg+"])
        for car in train
    ]
    decisions = []

    for car in incoming:
        predicted_mpg = 0.0
        if training:
            volume = log(car["Volume"])
            year = car["Model"]
            cylinders = car["Clndrs"]
            origin = car["origin"]

            neighbors = []
            for other_volume, other_year, other_cylinders, other_origin, mpg in training:
                distance = (
                    ((volume - other_volume) / 0.25) ** 2
                    + ((year - other_year) / 3.0) ** 2
                    + 0.75 * (cylinders != other_cylinders)
                    + 0.5 * (origin != other_origin)
                )
                neighbors.append((distance, mpg))

            neighbors.sort(key=lambda neighbor: neighbor[0])
            cutoff = neighbors[min(11, len(neighbors) - 1)][0]
            bandwidth = max(0.25, cutoff)
            weighted_mpg = 0.0
            total_weight = 0.0
            for distance, mpg in neighbors:
                if distance > cutoff:
                    break
                weight = exp(-2.0 * distance / bandwidth)
                weighted_mpg += weight * mpg
                total_weight += weight
            predicted_mpg = weighted_mpg / total_weight

        decisions.append("reject" if predicted_mpg < threshold else "accept")

    return {"decisions": decisions}
