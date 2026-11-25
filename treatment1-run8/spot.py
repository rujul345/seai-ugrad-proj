from math import exp, isfinite, log


def spot(train, test):
    """Score unusual measurements and MPG claims against comparable cars."""
    if not test:
        return {"scores": [], "flags": []}

    columns = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    distance_scales = (2.0, 0.20, 2.5, 500.0, 3.0)
    minimum_residuals = (1.0, 0.18, 2.0, 350.0, 2.5, 5.0)

    def measurements(car):
        values = []
        for column in columns:
            value = car.get(column)
            if value is None or not isfinite(value) or value <= 0:
                values.append(None)
            elif column in ("Clndrs", "Model") and value != int(value):
                values.append(None)
            elif column == "Model" and not 70 <= value <= 82:
                values.append(None)
            else:
                values.append(log(value) if column == "Volume" else float(value))

        origin = car.get("origin")
        return tuple(values), origin if origin in (1, 2, 3) else None

    known = [
        (car["car_id"], *measurements(car))
        for car in train
    ]

    def residuals(car_id, values, origin):
        neighbors = [[] for column in columns]
        for other_id, other_values, other_origin in known:
            if other_id == car_id:
                continue

            # Leave the measurement being checked out of its own peer distance.
            # MPG is reserved for comparing claims after selecting peers.
            parts = [
                min(100.0, abs(left - right) / scale) ** 2
                if left is not None and right is not None else 1.0
                for left, right, scale in zip(values, other_values, distance_scales)
            ]
            origin_distance = 0.75 if origin != other_origin else 0.0
            distance = sum(parts) + origin_distance
            parts.append(0.0)
            for index, (part, other_value) in enumerate(zip(parts, other_values)):
                if other_value is not None:
                    neighbors[index].append((distance - part, other_value))

        errors = []
        for value, peers in zip(values, neighbors):
            if value is None or not peers:
                errors.append(0.0)
                continue

            peers.sort()
            nearest = peers[0][0]
            cutoff = peers[min(12, len(peers)) - 1][0]
            bandwidth = max(1.0, cutoff - nearest)
            weighted_total = 0.0
            total_weight = 0.0
            for distance, peer_value in peers:
                if distance > cutoff:
                    break
                weight = exp(-2.0 * (distance - nearest) / bandwidth)
                weighted_total += weight * peer_value
                total_weight += weight

            expected = weighted_total / total_weight
            errors.append(abs(value - expected))
        return errors

    # Calibrate on cars excluded from their own peer sets, so normal
    # variation and prediction error both contribute to the reference limits.
    calibration = [
        residuals(car_id, values, origin) for car_id, values, origin in known
    ]
    limits = list(minimum_residuals)
    for index, errors in enumerate(zip(*calibration)):
        ordered = sorted(errors)
        quantile = 0.98 if columns[index] == "Mpg+" else 0.99
        upper = ordered[int(quantile * (len(ordered) - 1))]
        limits[index] = max(limits[index], 1.1 * upper)

    scores = []
    flags = []
    for car in test:
        values, origin = measurements(car)
        errors = residuals(car["car_id"], values, origin)
        score = max(error / limit for error, limit in zip(errors, limits))
        if origin is None or None in values:
            score = max(score, 2.0)
        scores.append(score)
        flags.append(score > 1.0)

    return {"scores": scores, "flags": flags}
