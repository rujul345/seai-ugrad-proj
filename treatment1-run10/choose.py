from math import exp, fsum, log, sqrt


def choose(train, candidates, budget, objective, oracle):
    """Test-drive promising candidates and return the measured extreme."""
    if budget < 1 or not candidates:
        raise ValueError("At least one candidate and one test drive are required")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    best = objective == "best"
    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))

    def features(car):
        return (
            log(car["Volume"]) / 0.35,
            car["Model"] / 4.0,
            car["Clndrs"] / 2.0,
            car["origin"],
        )

    def goal_scale(rows):
        scales = []
        for column, maximize in goals:
            low = min(row[column] for row in rows)
            high = max(row[column] for row in rows)
            if high > low:
                scales.append((column, high if maximize else low, high - low))
        return scales

    def score(row, scales):
        distance = fsum(
            ((row[column] - ideal) / span) ** 2
            for column, ideal, span in scales
        )
        return -distance if best else distance

    def estimate(query, examples):
        neighbors = []
        for point, value in examples:
            offsets = tuple(point[i] - query[i] for i in range(3))
            distance = sum(offset * offset for offset in offsets)
            if point[3] != query[3]:
                distance += 0.75
            neighbors.append((distance, offsets, value))

        neighbors.sort(key=lambda item: item[0])
        bandwidth = max(0.15, neighbors[min(15, len(neighbors) - 1)][0])
        matrix = [[0.0] * 5 for _ in range(4)]
        weighted_rows = []
        for distance, offsets, value in neighbors:
            gap = distance - neighbors[0][0]
            if gap > 10.0 * bandwidth:
                break
            weight = exp(-1.25 * gap / bandwidth)
            row = (1.0, *offsets)
            weighted_rows.append((weight, row, value))
            for i in range(4):
                factor = weight * row[i]
                for j in range(4):
                    matrix[i][j] += factor * row[j]
                matrix[i][4] += factor * value

        total_weight = matrix[0][0]
        for i in range(1, 4):
            matrix[i][i] += 0.05 * total_weight

        for i in range(4):
            pivot = matrix[i][i]
            for j in range(i, 5):
                matrix[i][j] /= pivot
            for k in range(4):
                if k != i:
                    factor = matrix[k][i]
                    for j in range(i, 5):
                        matrix[k][j] -= factor * matrix[i][j]

        coefficients = [row[4] for row in matrix]
        variance = fsum(
            weight * (value - sum(a * b for a, b in zip(row, coefficients))) ** 2
            for weight, row, value in weighted_rows
        ) / total_weight
        return coefficients[0], sqrt(variance)

    remaining = {car["car_id"]: features(car) for car in candidates}
    training_points = [(features(car), car) for car in train]
    scales = goal_scale(train) if train else []
    training_examples = [
        (point, score(car, scales)) for point, car in training_points
    ]
    inspected_ids = []
    measured = []

    for _ in range(min(budget, len(remaining))):
        examples = training_examples + [
            (point, score(values, scales)) for point, values in measured
        ]

        def priority(car_id):
            point = remaining[car_id]
            volume, year, cylinders, _ = point
            # Size and model year provide an initial ranking without labels.
            prior = 0.5 * year - volume - 0.25 * cylinders
            if not best:
                prior = -prior
            if examples and scales:
                mean, spread = estimate(point, examples)
                value = mean + 0.75 * spread
            else:
                value = prior
            return value, prior, -car_id if best else car_id

        car_id = max(remaining, key=priority)
        point = remaining.pop(car_id)
        values = oracle(car_id)
        inspected_ids.append(car_id)
        measured.append((point, values))
        if not train:
            scales = goal_scale([goals for _, goals in measured])

    selected_id = max(
        zip(inspected_ids, measured),
        key=lambda item: (
            score(item[1][1], scales),
            -item[0] if best else item[0],
        ),
    )[0]
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
