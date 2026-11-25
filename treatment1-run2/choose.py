from math import exp, log, sqrt


def choose(train, candidates, budget, objective, oracle):
    """Return the best or worst measured candidate within the test-drive budget."""
    if not candidates or budget <= 0:
        raise ValueError("Selecting a car requires a candidate and a test drive.")

    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1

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

    def goal_bounds(rows):
        bounds = []
        for goal in goals:
            low = min(row[goal] for row in rows)
            high = max(row[goal] for row in rows)
            if high > low:
                bounds.append((goal, low if goal == "Lbs-" else high, high - low))
        return bounds

    def score(row, bounds):
        return direction * sum(
            ((row[goal] - ideal) / span) ** 2
            for goal, ideal, span in bounds
        )

    def priority(query, samples):
        neighbors = []
        for values, target in samples:
            offsets = [
                value - center if value is not None and center is not None else 0.0
                for value, center in zip(values[:3], query[:3])
            ]
            distance = sum(offset * offset for offset in offsets)
            if values[3] is not None and query[3] is not None and values[3] != query[3]:
                distance += 0.65 ** 2
            neighbors.append((distance, [1.0, *offsets], target))

        neighbors.sort(key=lambda neighbor: neighbor[0])
        neighbors = neighbors[:32]
        nearest = neighbors[0][0]
        bandwidth = max(0.04, neighbors[min(23, len(neighbors) - 1)][0])

        # Fit a local linear model whose intercept is the score at the query.
        equations = [[0.0] * 5 for _ in range(4)]
        weighted = []
        for distance, row, target in neighbors:
            weight = exp(-2.0 * (distance - nearest) / bandwidth)
            weighted.append((weight, row, target))
            for i, value in enumerate(row):
                weighted_value = weight * value
                for j, other in enumerate(row):
                    equations[i][j] += weighted_value * other
                equations[i][4] += weighted_value * target

        total_weight = equations[0][0]
        for i in range(1, 4):
            equations[i][i] += 0.035 * total_weight

        for pivot in range(3, 0, -1):
            for i in range(pivot):
                factor = equations[i][pivot] / equations[pivot][pivot]
                for j in range(i, pivot):
                    equations[i][j] -= factor * equations[j][pivot]
                equations[i][4] -= factor * equations[pivot][4]

        coefficients = []
        for i, equation in enumerate(equations):
            fitted = sum(equation[j] * value for j, value in enumerate(coefficients))
            coefficients.append((equation[4] - fitted) / equation[i])

        variance = sum(
            weight * (target - sum(value * coef for value, coef in zip(row, coefficients))) ** 2
            for weight, row, target in weighted
        ) / total_weight

        # Favor promising cars and give uncertain predictions some exploration.
        return coefficients[0] - 0.5 * sqrt(variance)

    training = [(features(car), car) for car in train]
    remaining = {car["car_id"]: features(car) for car in candidates}
    measured = {}
    inspected_ids = []
    bounds = goal_bounds(train) if train else []

    for _ in range(min(budget, len(remaining))):
        if not train and measured:
            bounds = goal_bounds([row for _, row in measured.values()])

        samples = [
            (values, score(row, bounds))
            for values, row in [*training, *measured.values()]
        ]
        if samples and bounds:
            car_id = min(
                remaining,
                key=lambda car_id: (
                    priority(remaining[car_id], samples),
                    direction * car_id,
                ),
            )
        else:
            car_id = min(remaining, key=lambda car_id: direction * car_id)

        values = remaining.pop(car_id)
        measured[car_id] = (values, oracle(car_id))
        inspected_ids.append(car_id)

    if not train:
        bounds = goal_bounds([row for _, row in measured.values()])

    selected_id = min(
        inspected_ids,
        key=lambda car_id: (score(measured[car_id][1], bounds), direction * car_id),
    )
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
