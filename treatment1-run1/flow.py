from math import sqrt


def flow(train, incoming, threshold=30):
    """Classify each incoming car against the minimum MPG requirement."""
    numeric_columns = (("Clndrs", 0.5), ("Volume", 2.0), ("Model", 2.0))
    rows = [
        (
            tuple(car.get(column) for column, _ in numeric_columns),
            car.get("origin"),
            car["Mpg+"] < threshold,
        )
        for car in train
    ]

    scales = []
    for index, (_, weight) in enumerate(numeric_columns):
        values = [features[index] for features, _, _ in rows
                  if features[index] is not None]
        span = max(values) - min(values) if values else 0
        scales.append((span or 1, weight))

    neighbor_count = max(1, round(sqrt(len(rows)) / 2))
    decisions = []

    for car in incoming:
        features = tuple(car.get(column) for column, _ in numeric_columns)
        origin = car.get("origin")
        neighbors = []

        for known_features, known_origin, below_threshold in rows:
            distance = 0.0
            for value, known_value, (span, weight) in zip(
                features, known_features, scales
            ):
                if value is not None and known_value is not None:
                    distance += weight * ((value - known_value) / span) ** 2
            if origin is not None and known_origin is not None:
                if origin != known_origin:
                    distance += 0.12
            neighbors.append((distance, below_threshold))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        reject_weight = 0.0
        accept_weight = 0.0
        if neighbors:
            cutoff = neighbors[min(neighbor_count, len(neighbors)) - 1][0]
            for distance, below_threshold in neighbors:
                if distance > cutoff:
                    break
                weight = 1.0 / (0.01 + distance)
                if below_threshold:
                    reject_weight += weight
                else:
                    accept_weight += weight

        decisions.append("reject" if reject_weight > accept_weight else "accept")

    return {"decisions": decisions}