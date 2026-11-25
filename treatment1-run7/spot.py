from math import exp, hypot, isfinite, sqrt


def spot(train, test):
    """Score unusual measurements and MPG claims against comparable cars."""
    if not test:
        return {"scores": [], "flags": []}

    columns = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
    distance_scales = (2.0, 45.0, 3.0, 1.5, 450.0, 3.0, 6.0)
    noise_floors = {0: 0.5, 1: 12.0, 2: 1.5, 4: 120.0, 5: 1.2, 6: 2.5}
    numeric = tuple(noise_floors)

    def measurements(car):
        values = [car[column] for column in columns]
        for index, value in enumerate(values):
            if value is None or not isfinite(value) or value <= 0:
                values[index] = None

        if values[0] not in (3, 4, 5, 6, 8):
            values[0] = None
        if values[2] not in range(70, 83):
            values[2] = None
        if values[3] not in (1, 2, 3):
            values[3] = None
        return tuple(values)

    examples = [(car["car_id"], measurements(car)) for car in train]

    def score(car_id, point):
        suspiciousness = 10.0 if None in point else 0.0
        neighbors = []
        for other_id, other in examples:
            if other_id == car_id:
                continue
            differences = tuple(
                0.0 if left is None or right is None else
                float(left != right) / scale if index == 3 else
                (left - right) / scale
                for index, (left, right, scale) in enumerate(
                    zip(point, other, distance_scales)
                )
            )
            neighbors.append((differences, other))

        for target in numeric:
            actual = point[target]
            if actual is None:
                continue

            # Compare each measurement against peers selected using other
            # measurements. MPG never helps select peers for any target.
            context = tuple(index for index in range(6) if index != target)
            peers = [
                (hypot(*(differences[index] for index in context)), other[target])
                for differences, other in neighbors
                if other[target] is not None
            ]
            if not peers:
                continue
            peers.sort()
            nearest = peers[0][0]
            bandwidth = max(0.6, peers[min(11, len(peers) - 1)][0] - nearest)
            weighted = [
                (exp(-2.0 * (distance - nearest) / bandwidth), value)
                for distance, value in peers
                if distance - nearest <= 4.0 * bandwidth
            ]
            total_weight = sum(weight for weight, _ in weighted)
            expected = sum(weight * value for weight, value in weighted) / total_weight
            variance = sum(
                weight * (value - expected) ** 2 for weight, value in weighted
            ) / total_weight
            deviation = sqrt(variance + noise_floors[target] ** 2)
            suspiciousness = max(suspiciousness, abs(actual - expected) / deviation)

        return float(suspiciousness)

    # Calibrate the maximum residual on cars scored without their own records.
    threshold = 3.0
    if len(examples) >= 25:
        baseline = sorted(score(car_id, point) for car_id, point in examples)
        threshold = max(threshold, baseline[int(0.975 * (len(baseline) - 1))])

    scores = [score(car["car_id"], measurements(car)) for car in test]
    return {"scores": scores, "flags": [value > threshold for value in scores]}
