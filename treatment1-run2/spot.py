from math import exp, isfinite, log, sqrt


def spot(train, test):
    """Score unusual measurements and MPG claims against comparable cars."""
    if not test:
        return {"scores": [], "flags": []}

    names = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    distance_scales = (2.5, 0.45, 5.0, 0.24, 3.0, 8.0)
    spread_floors = (0.65, 0.08, 1.5, 0.06, 1.25, 3.0)

    def profile(car):
        values = []
        for name in names:
            value = car.get(name)
            if value is None or not isfinite(value) or value <= 0:
                return None
            if name in ("Clndrs", "Model") and value != int(value):
                return None
            if name in ("Volume", "Lbs-"):
                value = log(value)
            values.append(value)

        origin = car.get("origin")
        if origin not in (1, 2, 3):
            return None
        return tuple(values), origin

    samples = []
    for car in train:
        measurements = profile(car)
        if measurements is not None:
            samples.append((car["car_id"], *measurements))

    bounds = [
        (min(column), max(column))
        for column in zip(*(values for _, values, _ in samples))
    ]

    def evidence(values, origin, car_id):
        peers = []
        for peer_id, peer_values, peer_origin in samples:
            if peer_id == car_id:
                continue
            offsets = tuple(
                min(abs(value - peer_value) / scale, 1e6) ** 2
                for value, peer_value, scale in zip(
                    values, peer_values, distance_scales
                )
            )
            origin_distance = 0.65 ** 2 if origin != peer_origin else 0.0
            peers.append((offsets, origin_distance, peer_values))

        if not peers:
            return 0.0

        score = 0.0
        for index, (value, floor, (low, high)) in enumerate(
            zip(values, spread_floors, bounds)
        ):
            # Omit the measurement being checked when choosing comparable cars.
            neighbors = [
                (
                    origin_distance
                    + sum(offsets[:index])
                    + sum(offsets[index + 1:]),
                    peer_values[index],
                )
                for offsets, origin_distance, peer_values in peers
            ]
            neighbors.sort(key=lambda neighbor: neighbor[0])
            neighbors = neighbors[:32]
            nearest = neighbors[0][0]
            bandwidth = max(0.08, neighbors[min(15, len(neighbors) - 1)][0])

            weighted = [
                (exp(-2.0 * (distance - nearest) / bandwidth), measurement)
                for distance, measurement in neighbors
            ]
            total_weight = sum(weight for weight, _ in weighted)
            center = sum(
                (weight / total_weight) * measurement
                for weight, measurement in weighted
            )
            # Scale before squaring so a large typo cannot overflow the score.
            spread_scale = max(floor, max(abs(x - center) for _, x in weighted))
            variance = sum(
                (weight / total_weight) * ((x - center) / spread_scale) ** 2
                for weight, x in weighted
            )
            spread = max(floor, spread_scale * sqrt(variance))

            residual = abs(value - center) / spread
            outside = max(low - value, value - high, 0.0) / floor
            score = max(score, residual, outside)

        return float(min(score, 1e12))

    # Calibrate the strongest signal per car using held-out training rows.
    baseline = sorted(
        evidence(values, origin, car_id)
        for car_id, values, origin in samples
    )
    threshold = 3.0
    if len(baseline) >= 30:
        threshold = max(threshold, baseline[int(0.97 * (len(baseline) - 1))])

    scores = []
    flags = []
    for car in test:
        measurements = profile(car)
        if measurements is None:
            score = 1e13
        else:
            values, origin = measurements
            score = evidence(values, origin, car["car_id"])
        scores.append(score)
        flags.append(score > threshold)

    return {"scores": scores, "flags": flags}
