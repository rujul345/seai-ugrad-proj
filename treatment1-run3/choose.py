from math import erfc, exp, log1p, pi, sqrt


def choose(train, candidates, budget, objective, oracle):
    """Use test drives to find an extreme on the three normalized goals."""
    if budget <= 0 or not candidates:
        raise ValueError("At least one candidate and one test drive are required.")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = -1 if objective == "best" else 1

    def goal_bounds(rows):
        bounds = []
        for goal in goals:
            values = [row[goal] for row in rows]
            low, high = min(values), max(values)
            ideal = low if goal.endswith("-") else high
            bounds.append((goal, ideal, high - low))
        return bounds

    def utility(row, bounds):
        return direction * sum(
            ((row[goal] - ideal) / span) ** 2
            for goal, ideal, span in bounds
            if span
        )

    def features(row):
        volume = row.get("Volume")
        return (
            log1p(volume) if volume is not None else None,
            row.get("Model"),
            row.get("Clndrs"),
            row.get("origin"),
        )

    def distance(left, right):
        total = sum(
            ((a - b) / scale) ** 2 if a is not None and b is not None else 0.5
            for a, b, scale in zip(left[:3], right[:3], (0.30, 3.0, 2.0))
        )
        if left[3] is not None and right[3] is not None:
            total += 0.6 * (left[3] != right[3])
        return total

    def expected_improvement(mean, deviation, target):
        gain = mean - target
        if deviation == 0:
            return max(0.0, gain)
        z = gain / deviation
        return (
            deviation * exp(-0.5 * z * z) / sqrt(2 * pi)
            + gain * 0.5 * erfc(-z / sqrt(2))
        )

    remaining = {car["car_id"]: features(car) for car in candidates}
    inspected_ids = []
    measured = {}

    if train:
        bounds = goal_bounds(train)
        observations = [(features(row), utility(row, bounds)) for row in train]
        scores = sorted(score for _, score in observations)
        target = scores[len(scores) * 9 // 10]
        spread = (scores[-1] - scores[0]) / 12

        # Keep each candidate's bandwidth fixed as test-drive evidence arrives.
        estimates = {}
        training_features = [inputs for inputs, _ in observations]
        for car_id, inputs in remaining.items():
            distances = [distance(inputs, other) for other in training_features]
            nearest = min(distances)
            bandwidth = max(0.16, sorted(distances)[min(11, len(distances) - 1)])
            weights = [exp(-(d - nearest) / bandwidth) for d in distances]
            weight_sum = sum(weights)
            score_sum = sum(w * s for w, s in zip(weights, scores_for_rows)) if False else sum(
                w * s for w, (_, s) in zip(weights, observations)
            )
            square_sum = sum(w * s * s for w, (_, s) in zip(weights, observations))
            estimates[car_id] = [nearest, bandwidth, weight_sum, score_sum, square_sum]

        def priority(car_id):
            _, _, weight, total, squares = estimates[car_id]
            mean = total / weight
            variance = max(0.0, squares / weight - mean * mean)
            deviation = sqrt(variance + (0.20 * spread) ** 2)
            return expected_improvement(mean, deviation, target), mean, -car_id

    else:
        def priority(car_id):
            volume, year, cylinders, _ = remaining[car_id]
            size = 5.0 if volume is None else volume
            age = 76 if year is None else year
            count = 6 if cylinders is None else cylinders
            return direction * (size + 0.12 * count - 0.06 * (age - 76)), -car_id

    for _ in range(min(budget, len(remaining))):
        car_id = max(remaining, key=priority)
        inputs = remaining.pop(car_id)
        result = oracle(car_id)
        inspected_ids.append(car_id)
        measured[car_id] = result

        if train:
            score = utility(result, bounds)
            target = max(target, score)
            for other_id, other_inputs in remaining.items():
                estimate = estimates[other_id]
                nearest, bandwidth = estimate[:2]
                offset = max(0.0, distance(inputs, other_inputs) - nearest)
                weight = 2.0 * exp(-offset / bandwidth)
                estimate[2] += weight
                estimate[3] += weight * score
                estimate[4] += weight * score * score

    if not train:
        bounds = goal_bounds(measured.values())
    selected_id = max(
        inspected_ids, key=lambda car_id: (utility(measured[car_id], bounds), -car_id)
    )
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
