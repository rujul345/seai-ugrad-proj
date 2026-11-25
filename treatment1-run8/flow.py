from math import exp, log


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car is likely to meet the MPG threshold."""
    known = [
        (
            car["Clndrs"],
            log(car["Volume"]),
            car["Model"],
            car["origin"],
            car["Mpg+"] >= threshold,
        )
        for car in train
    ]
    decisions = []

    for car in incoming:
        if not known:
            decisions.append("accept" if 0.0 >= threshold else "reject")
            continue

        cylinders = car["Clndrs"]
        volume = log(car["Volume"])
        year = car["Model"]
        origin = car["origin"]

        neighbors = []
        for other_cylinders, other_volume, other_year, other_origin, meets in known:
            distance = (
                ((volume - other_volume) / 0.20) ** 2
                + ((year - other_year) / 2.5) ** 2
                + ((cylinders - other_cylinders) / 2.0) ** 2
                + (0.75 if origin != other_origin else 0.0)
            )
            neighbors.append((distance, meets))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        nearest = neighbors[:12]
        minimum_distance = nearest[0][0]
        bandwidth = max(1.0, nearest[-1][0] - minimum_distance)

        accept_weight = 0.0
        reject_weight = 0.0
        for distance, meets in nearest:
            weight = exp(-2.0 * (distance - minimum_distance) / bandwidth)
            if meets:
                accept_weight += weight
            else:
                reject_weight += weight

        decisions.append("accept" if accept_weight >= reject_weight else "reject")

    return {"decisions": decisions}
