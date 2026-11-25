from math import exp, log, sqrt


def choose(train, candidates, budget, objective, oracle):
    """Use up to budget test drives to select the best or worst candidate."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget <= 0 or not candidates:
        raise ValueError("selection requires a candidate and a positive budget")

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    direction = 1 if objective == "best" else -1

    def features(car):
        volume = car["Volume"]
        return (
            car["Clndrs"],
            log(volume) if volume is not None else None,
            car["Model"],
            car["origin"],
        )

    def distance(left, right):
        total = 0.0
        shared = 0
        for a, b, scale in zip(left[:3], right[:3], (2.0, 0.20, 2.5)):
            if a is not None and b is not None:
                total += ((a - b) / scale) ** 2
                shared += 1
        if left[3] is not None and right[3] is not None:
            total += 0.75 * (left[3] != right[3])
            shared += 1
        return total * 4 / shared if shared else 4.0

    def goal_scales(cars):
        scales = []
        for column, maximize in goals:
            low = min(car[column] for car in cars)
            high = max(car[column] for car in cars)
            if high > low:
                scales.append((column, high if maximize else low, high - low))
        return scales

    def score(car, scales):
        return sum(((car[column] - ideal) / span) ** 2
                   for column, ideal, span in scales)

    def feature_prior(inputs):
        cylinders, volume, year, _ = inputs
        return (
            ((volume - 5.0) / 0.4 if volume is not None else 0.0)
            + ((cylinders - 5.0) / 2.0 if cylinders is not None else 0.0)
            - ((year - 76.0) / 5.0 if year is not None else 0.0)
        )

    def acquisition(inputs, known):
        neighbors = sorted((distance(inputs, other), value)
                           for other, value in known)
        nearest = neighbors[0][0]
        cutoff = neighbors[min(12, len(neighbors)) - 1][0]
        bandwidth = max(1.0, cutoff - nearest)

        weighted = []
        for separation, value in neighbors:
            if separation > cutoff:
                break
            weight = exp(-2.0 * (separation - nearest) / bandwidth)
            weighted.append((weight, value))

        total_weight = sum(weight for weight, _ in weighted)
        mean = sum(weight * value for weight, value in weighted) / total_weight
        variance = sum(weight * (value - mean) ** 2
                       for weight, value in weighted) / total_weight
        # Nearby cars with mixed results may still contain an extreme.
        return direction * mean - 0.25 * sqrt(variance)

    remaining = {car["car_id"]: features(car) for car in candidates}
    training = [(features(car), car) for car in train]
    scales = goal_scales(train) if train else []
    inspected_ids = []
    inspected = []

    for _ in range(min(budget, len(remaining))):
        # Keep the training normalization fixed when training goals vary.
        current_scales = scales
        if not current_scales and inspected:
            current_scales = goal_scales(
                [car for _, car in training + inspected]
            )
        known = [(inputs, score(car, current_scales))
                 for inputs, car in training + inspected]

        def priority(car_id):
            inputs = remaining[car_id]
            prior = direction * feature_prior(inputs)
            estimate = acquisition(inputs, known) if current_scales else prior
            return estimate, prior, direction * car_id

        car_id = min(remaining, key=priority)
        inputs = remaining.pop(car_id)
        goals_observed = oracle(car_id)
        inspected_ids.append(car_id)
        inspected.append((inputs, goals_observed))

    final_scales = scales or goal_scales(
        [car for _, car in training + inspected]
    )
    selected = min(
        range(len(inspected)),
        key=lambda index: (
            direction * score(inspected[index][1], final_scales),
            direction * inspected_ids[index],
        ),
    )
    return {"selected_id": inspected_ids[selected], "inspected_ids": inspected_ids}
