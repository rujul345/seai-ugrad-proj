from math import sqrt


def choose(train, candidates, budget, objective, oracle):
    """Select the best or worst inspected car on the three normalized goals."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    remaining = list(candidates)
    drives = min(budget, len(remaining))
    if drives < 1:
        raise ValueError("choose requires a candidate and at least one test drive")

    features = ("Clndrs", "Volume", "Model")
    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1
    training = list(train)
    inspected_ids = []
    inspected = []

    feature_ranges = {}
    for key in features:
        values = [car[key] for car in training + remaining if car[key] is not None]
        feature_ranges[key] = max(values) - min(values) if values else 0

    def feature_distance(left, right):
        total = 0.0
        for key, weight in zip(features, (0.75, 2.0, 1.0)):
            a, b = left[key], right[key]
            if a is None or b is None:
                gap = float(a is not None or b is not None)
            else:
                span = feature_ranges[key]
                gap = abs(a - b) / span if span else 0.0
            total += weight * gap * gap
        total += 0.25 * (left["origin"] != right["origin"])
        return sqrt(total)

    def goal_ranges(rows):
        return [
            (min(row[key] for row in rows), max(row[key] for row in rows))
            for key in goals
        ]

    def loss(row, bounds):
        gaps = []
        for index, (key, (low, high)) in enumerate(zip(goals, bounds)):
            if high > low:
                gap = (row[key] - low) if index == 0 else (high - row[key])
                # Preserve distinctions among cars outside the training range.
                gaps.append(max(0.0, gap / (high - low)))
        return sqrt(sum(gap * gap for gap in gaps) / len(gaps)) if gaps else 0.0

    bounds = goal_ranges(training) if training else []
    known = [(car, car) for car in training]
    distances = {
        car["car_id"]: {
            other["car_id"]: feature_distance(car, other)
            for other in training + remaining
        }
        for car in remaining
    }

    def priority(car, scored):
        if not scored:
            return 0.0
        by_id = distances[car["car_id"]]
        neighbors = sorted(
            ((by_id[other["car_id"]], score) for other, score in scored),
            key=lambda pair: pair[0],
        )[:12]
        weighted = [(1.0 / (0.06 + distance) ** 2, score)
                    for distance, score in neighbors]
        mass = sum(weight for weight, _ in weighted)
        mean = sum(weight * score for weight, score in weighted) / mass
        spread = sqrt(sum(weight * (score - mean) ** 2
                          for weight, score in weighted) / mass)
        nearest_drive = min(
            (by_id[other["car_id"]] for other, _ in inspected), default=1.0
        )
        exploration = min(1.0, nearest_drive / 0.25)
        return -direction * mean + exploration * (0.35 * spread + 0.12 * neighbors[0][0])

    for _ in range(drives):
        if not training and inspected:
            bounds = goal_ranges([values for _, values in inspected])
        scored = [(car, loss(values, bounds)) for car, values in known]
        car = max(remaining, key=lambda item: (priority(item, scored), -item["car_id"]))
        remaining.remove(car)
        car_id = car["car_id"]
        values = oracle(car_id)
        inspected_ids.append(car_id)
        inspected.append((car, values))
        known.append((car, values))

    if not training:
        bounds = goal_ranges([values for _, values in inspected])
    selected, _ = min(inspected, key=lambda pair: direction * loss(pair[1], bounds))
    return {"selected_id": selected["car_id"], "inspected_ids": inspected_ids}