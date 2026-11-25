from math import exp, log1p


def guess(train, test):
    """Return one predicted MPG float per test car, in test order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [30.0 for _ in test]}

    columns = ("Volume", "Model", "Clndrs")
    scales = (0.35, 4.0, 2.0)
    origins = (1, 2, 3)

    def numeric_features(car):
        volume = car.get("Volume")
        return (
            log1p(volume) if volume is not None else None,
            car.get("Model"),
            car.get("Clndrs"),
        )

    rows = [
        (numeric_features(car), car.get("origin"), float(car["Mpg+"]))
        for car in train
    ]
    values = [row[2] for row in rows]
    low, high = min(values), max(values)

    def predict(car):
        target = numeric_features(car)
        origin = car.get("origin")
        neighbors = []

        for features, source_origin, mpg in rows:
            offsets = [
                (value - center) / scale
                if value is not None and center is not None else 0.0
                for value, center, scale in zip(features, target, scales)
            ]
            origin_offsets = [
                float(source_origin == group) - float(origin == group)
                if source_origin is not None and origin is not None else 0.0
                for group in origins
            ]
            distance = (
                offsets[0] ** 2
                + offsets[1] ** 2
                + 0.35 * offsets[2] ** 2
                + 0.30 * sum(offset ** 2 for offset in origin_offsets)
            )
            neighbors.append((distance, [1.0, *offsets, *origin_offsets], mpg))

        distances = sorted(distance for distance, _, _ in neighbors)
        bandwidth = max(0.15, distances[min(23, len(distances) - 1)])
        size = 1 + len(columns) + len(origins)
        system = [[0.0] * (size + 1) for _ in range(size)]

        for distance, features, mpg in neighbors:
            weight = exp(-distance / bandwidth)
            for i, feature in enumerate(features):
                weighted_feature = weight * feature
                for j, other in enumerate(features):
                    system[i][j] += weighted_feature * other
                system[i][-1] += weighted_feature * mpg

        penalty = 0.06 * system[0][0]
        for i in range(1, size):
            system[i][i] += penalty

        # Eliminate the slopes to obtain the fitted MPG at the target.
        for i in range(size - 1, 0, -1):
            pivot = system[i][i]
            for j in range(i):
                factor = system[j][i] / pivot
                for k in range(i):
                    system[j][k] -= factor * system[i][k]
                system[j][-1] -= factor * system[i][-1]

        mpg = system[0][-1] / system[0][0]
        return float(min(high, max(low, mpg)))

    return {"mpg": [predict(car) for car in test]}
