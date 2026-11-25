from math import exp, log, sqrt


def choose(train, candidates, budget, objective, oracle):
    """Search for an extreme car and select it from the measured results."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("choosing a car requires a candidate and a test drive")

    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1

    def goal_ranges(rows):
        ranges = []
        for goal in goals:
            values = [row[goal] for row in rows]
            low, high = min(values), max(values)
            if high > low:
                ideal = low if goal.endswith("-") else high
                ranges.append((goal, ideal, high - low))
        return ranges

    def score(row, ranges):
        return sum(
            ((row[goal] - ideal) / span) ** 2
            for goal, ideal, span in ranges
        )

    def features(car):
        return log(car["Volume"]), car["Model"], car["Clndrs"], car["origin"]

    def distance(left, right):
        volume, year, cylinders, origin = left
        other_volume, other_year, other_cylinders, other_origin = right
        return (
            ((volume - other_volume) / 0.25) ** 2
            + ((year - other_year) / 3.0) ** 2
            + 0.75 * (cylinders != other_cylinders)
            + 0.5 * (origin != other_origin)
        )

    remaining = {car["car_id"]: features(car) for car in candidates}
    training = [(features(car), car) for car in train]
    fixed_ranges = goal_ranges(train) if train else []
    inspected_ids = []
    measured = []

    def priority(car_id):
        point = remaining[car_id]
        volume, year, _, _ = point
        # Smaller engines and newer model years provide a starting order
        # when there is too little goal data to distinguish candidates.
        prior = direction * (volume - year / 20.0)
        if not ranges:
            return prior, direction * car_id

        neighbors = sorted(
            (distance(point, known_point), known_score)
            for known_point, known_score in scored
        )
        cutoff = neighbors[min(11, len(neighbors) - 1)][0]
        bandwidth = max(0.25, cutoff)
        weighted = [
            (exp(-2.0 * separation / bandwidth), known_score)
            for separation, known_score in neighbors
            if separation <= cutoff
        ]
        total_weight = sum(weight for weight, _ in weighted)
        mean = sum(weight * value for weight, value in weighted) / total_weight
        variance = sum(
            weight * (value - mean) ** 2 for weight, value in weighted
        ) / total_weight
        # Give candidates with a wider range of plausible outcomes a
        # modest advantage when their predicted scores are similar.
        return direction * mean - 0.25 * sqrt(variance), prior, direction * car_id

    for _ in range(min(budget, len(remaining))):
        ranges = fixed_ranges
        if not train and measured:
            ranges = goal_ranges([result for _, result in measured])
        scored = [(point, score(row, ranges)) for point, row in training]

        car_id = min(remaining, key=priority)
        point = remaining.pop(car_id)
        result = oracle(car_id)
        inspected_ids.append(car_id)
        measured.append((car_id, result))
        training.append((point, result))

        # With fixed normalization, zero is the lowest possible score.
        if objective == "best" and fixed_ranges and score(result, fixed_ranges) == 0:
            break

    ranges = fixed_ranges if train else goal_ranges([row for _, row in measured])
    selected_id, _ = min(
        measured,
        key=lambda item: (direction * score(item[1], ranges), direction * item[0]),
    )
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
