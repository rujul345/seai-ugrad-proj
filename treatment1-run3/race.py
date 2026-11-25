from math import exp, log1p


def race(train, test, baseline):
    """Return MPG predictions from the model and the supplied baseline."""
    model_predictions = []

    if test and train:
        origins = (1, 2, 3)

        def features(car):
            return (
                log1p(car["Volume"]) / 0.35,
                car["Model"] / 4.0,
                car["Clndrs"] / 2.0,
                *(float(car["origin"] == origin) for origin in origins),
            )

        rows = [(features(car), float(car["Mpg+"])) for car in train]
        low = min(mpg for _, mpg in rows)
        high = max(mpg for _, mpg in rows)
        size = 1 + len(rows[0][0])

        def local_fit(neighbors, nearest, bandwidth, ridge):
            system = [[0.0] * (size + 1) for _ in range(size)]
            for distance, offsets, mpg in neighbors:
                weight = exp(-(distance - nearest) / bandwidth)
                for i, offset in enumerate(offsets):
                    weighted_offset = weight * offset
                    for j in range(i + 1):
                        system[i][j] += weighted_offset * offsets[j]
                    system[i][-1] += weighted_offset * mpg

            penalty = ridge * system[0][0]
            for i in range(1, size):
                system[i][i] += penalty

            # The offsets are centered on the test car, so only the
            # fitted intercept is needed. Store the lower triangle.
            for i in range(size - 1, 0, -1):
                pivot = system[i][i]
                for j in range(i):
                    factor = system[i][j] / pivot
                    for k in range(j + 1):
                        system[j][k] -= factor * system[i][k]
                    system[j][-1] -= factor * system[i][-1]

            return system[0][-1] / system[0][0]

        for car in test:
            target = features(car)
            neighbors = []
            for source, mpg in rows:
                offsets = tuple(a - b for a, b in zip(source, target))
                volume, year, cylinders = offsets[:3]
                distance = (
                    volume ** 2
                    + year ** 2
                    + 0.35 * cylinders ** 2
                    + 0.30 * sum(offset ** 2 for offset in offsets[3:])
                )
                neighbors.append((distance, (1.0, *offsets), mpg))

            distances = sorted(distance for distance, _, _ in neighbors)
            nearest = distances[0]
            local_bandwidth = max(0.15, distances[min(15, len(rows) - 1)])
            broad_bandwidth = max(0.30, distances[min(39, len(rows) - 1)])
            local = local_fit(neighbors, nearest, local_bandwidth, 0.045)
            broad = local_fit(neighbors, nearest, broad_bandwidth, 0.06)
            mpg = 0.65 * local + 0.35 * broad
            model_predictions.append(float(min(high, max(low, mpg))))
    elif test:
        model_predictions = [30.0 for _ in test]

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(mpg) for mpg in baseline(train, test)],
    }
