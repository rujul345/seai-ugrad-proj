from heapq import nsmallest

import ezr


def flow(train, incoming, threshold=30):
    """Predict MPG and decide on each car as it arrives."""
    numeric = ("Volume", "Model", "Clndrs")
    columns = [
        ezr.adds((car[name] for car in train), ezr.Num(name))
        for name in numeric
    ]

    def features(car):
        return tuple(ezr.norm(col, car[col.txt]) for col in columns)

    examples = [
        (features(car), car["origin"], car["car_id"], car["Mpg+"])
        for car in train
    ]
    decisions = []
    for car in incoming:
        mpg = 0.0
        if examples:
            volume, year, cylinders = features(car)
            origin = car["origin"]
            neighbors = []
            for (v, y, c), other_origin, car_id, observed_mpg in examples:
                distance = (
                    2.0 * (volume - v) ** 2
                    + (year - y) ** 2
                    + 0.5 * (cylinders - c) ** 2
                    + 0.04 * (origin != other_origin)
                )
                neighbors.append((distance, car_id, observed_mpg))

            weighted_mpg = total_weight = 0.0
            for distance, _, observed_mpg in nsmallest(12, neighbors):
                weight = 1.0 / (0.005 + distance)
                weighted_mpg += weight * observed_mpg
                total_weight += weight
            mpg = weighted_mpg / total_weight

        decisions.append("reject" if mpg < threshold else "accept")

    return {"decisions": decisions}
