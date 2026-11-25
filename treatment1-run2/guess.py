from math import exp, log


def guess(train, test):
    """Return one predicted MPG as a float per test car, in input order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    def features(car):
        cylinders = car.get("Clndrs")
        volume = car.get("Volume")
        year = car.get("Model")
        return (
            None if cylinders is None else cylinders / 2.5,
            None if volume is None or volume <= 0 else log(volume) / 0.45,
            None if year is None else year / 5.0,
            car.get("origin"),
        )

    samples = [(features(car), float(car["Mpg+"])) for car in train]
    lowest = min(mpg for _, mpg in samples)
    highest = max(mpg for _, mpg in samples)
    bandwidth_rank = min(23, len(samples) - 1)
    predictions = []

    for car in test:
        query = features(car)
        neighbors = []
        for values, mpg in samples:
            offsets = [
                value - target if value is not None and target is not None else 0.0
                for value, target in zip(values[:3], query[:3])
            ]
            different_origin = (
                values[3] is not None
                and query[3] is not None
                and values[3] != query[3]
            )
            distance = sum(offset * offset for offset in offsets)
            if different_origin:
                distance += 0.65 ** 2
            neighbors.append((distance, offsets, mpg))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        bandwidth = max(0.04, neighbors[bandwidth_rank][0])

        # Fit a weighted local linear model centered on the query. Its
        # intercept is the prediction at the query's feature values.
        equations = [[0.0] * 5 for _ in range(4)]
        nearest_distance = neighbors[0][0]
        for distance, offsets, mpg in neighbors:
            weight = exp(-2.0 * (distance - nearest_distance) / bandwidth)
            row = [1.0, *offsets]
            for i, value in enumerate(row):
                weighted_value = weight * value
                for j, other in enumerate(row):
                    equations[i][j] += weighted_value * other
                equations[i][4] += weighted_value * mpg

        # Shrink slopes in sparse neighborhoods and when inputs are correlated.
        penalty = 0.035 * equations[0][0]
        for i in range(1, 4):
            equations[i][i] += penalty

        # Eliminate slope terms to solve for the intercept alone.
        for pivot in range(3, 0, -1):
            for i in range(pivot):
                factor = equations[i][pivot] / equations[pivot][pivot]
                for j in range(pivot):
                    equations[i][j] -= factor * equations[pivot][j]
                equations[i][4] -= factor * equations[pivot][4]

        mpg = equations[0][4] / equations[0][0]
        predictions.append(float(min(highest, max(lowest, mpg))))

    return {"mpg": predictions}
