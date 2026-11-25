from math import erf, exp, log, pi, sqrt


def choose(train, candidates, budget, objective, oracle):
    """Use test drives to search for the best or worst overall candidate."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget <= 0 or not candidates:
        raise ValueError("at least one candidate and one test drive are required")

    goals = []
    for column, maximize, default_low, default_high in (
        ("Lbs-", False, 1600, 5200),
        ("Acc+", True, 8, 25),
        ("Mpg+", True, 10, 50),
    ):
        if train:
            low = min(car[column] for car in train)
            high = max(car[column] for car in train)
        else:
            low, high = default_low, default_high
        if high > low:
            goals.append((column, high if maximize else low, high - low))

    direction = -1 if objective == "best" else 1

    def utility(car):
        return direction * sum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in goals
        )

    def features(car):
        return (
            car["Clndrs"] / 2.0,
            log(car["Volume"]) / 0.25,
            car["Model"] / 3.0,
            car["origin"],
        )

    def distance(left, right):
        return (
            (left[0] - right[0]) ** 2
            + (left[1] - right[1]) ** 2
            + (left[2] - right[2]) ** 2
            + 0.35 * (left[3] != right[3])
        )

    observations = [(features(car), utility(car)) for car in train]
    remaining = {car["car_id"]: features(car) for car in candidates}
    inspected_ids = []
    selected_id = None
    best_utility = None

    def acquisition(point):
        if not observations:
            return 0.0

        neighbors = sorted(
            (distance(point, other), value) for other, value in observations
        )
        bandwidth = max(0.2, neighbors[min(9, len(neighbors) - 1)][0])
        nearest = neighbors[0][0]
        weighted = [
            (exp(-2.0 * (dist - nearest) / bandwidth), value)
            for dist, value in neighbors
            if dist - nearest <= 4.0 * bandwidth
        ]
        total_weight = sum(weight for weight, _ in weighted)
        mean = sum(weight * value for weight, value in weighted) / total_weight
        if best_utility is None:
            return mean

        # Allow for local goal variation and uncertainty away from known cars.
        variance = sum(
            weight * (value - mean) ** 2 for weight, value in weighted
        ) / total_weight
        deviation = sqrt(variance + 0.04 ** 2 * (1.0 + min(nearest, 4.0)))
        improvement = mean - best_utility
        z = improvement / deviation
        density = exp(-0.5 * z * z) / sqrt(2.0 * pi)
        probability = 0.5 * (1.0 + erf(z / sqrt(2.0)))
        expected_improvement = improvement * probability + deviation * density
        return max(0.0, expected_improvement), mean

    for _ in range(min(budget, len(remaining))):
        car_id = max(
            remaining, key=lambda candidate_id: (
                acquisition(remaining[candidate_id]), -candidate_id
            )
        )
        point = remaining.pop(car_id)
        value = utility(oracle(car_id))
        inspected_ids.append(car_id)
        observations.append((point, value))

        if best_utility is None or (value, -car_id) > (best_utility, -selected_id):
            selected_id = car_id
            best_utility = value

    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
