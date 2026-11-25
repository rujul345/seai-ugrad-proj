from math import exp, sqrt


def choose(train, candidates, budget, objective, oracle):
    """Find an extreme car using at most budget test drives."""
    if not candidates or budget <= 0:
        raise ValueError("Choosing a car requires a candidate and a test drive.")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1

    def goal_bounds(cars):
        bounds = []
        for goal in goals:
            values = [car[goal] for car in cars]
            low, high = min(values), max(values)
            if high > low:
                bounds.append((goal, low, high))
        return bounds

    def loss(car, bounds):
        total = 0.0
        for goal, low, high in bounds:
            gap = car[goal] - low if goal == "Lbs-" else high - car[goal]
            total += (max(0.0, gap) / (high - low)) ** 2
        return direction * total

    def similarity(first, second):
        cylinders = (first["Clndrs"] - second["Clndrs"]) / 2.0
        volume = (first["Volume"] - second["Volume"]) / 45.0
        year = (first["Model"] - second["Model"]) / 3.0
        origin_penalty = 1.5 if first["origin"] != second["origin"] else 0.0
        distance = cylinders ** 2 + volume ** 2 + year ** 2 + origin_penalty
        return exp(-0.5 * distance)

    pending = {car["car_id"]: car for car in candidates}
    inspected = {}
    training_bounds = goal_bounds(train) if train else []
    training_losses = [loss(car, training_bounds) for car in train]
    training_weights = {
        car_id: [similarity(car, example) for example in train]
        for car_id, car in pending.items()
    }

    for _ in range(min(budget, len(pending))):
        bounds = training_bounds if train else (
            goal_bounds(list(inspected.values())) if inspected else []
        )
        observed_losses = {
            car_id: loss(goals_seen, bounds)
            for car_id, goals_seen in inspected.items()
        }
        examples = training_losses + list(observed_losses.values())
        baseline = sum(examples) / len(examples) if examples else 0.0
        spread = (
            sqrt(sum((value - baseline) ** 2 for value in examples) / len(examples))
            if examples else 0.0
        )

        def priority(car_id):
            car = pending[car_id]
            weights = training_weights[car_id]
            support = sum(weights)
            total = sum(weight * value for weight, value in zip(weights, training_losses))
            for inspected_id, observed_loss in observed_losses.items():
                weight = 2.0 * similarity(car, candidate_by_id[inspected_id])
                support += weight
                total += weight * observed_loss

            estimate = (total + 0.5 * baseline) / (support + 0.5)
            exploration = 0.4 * spread / sqrt(1.0 + support)
            return (
                estimate - exploration,
                direction * car["Volume"],
                -direction * car["Model"],
                car_id,
            )

        candidate_by_id = {car["car_id"]: car for car in candidates}
        car_id = min(pending, key=priority)
        inspected[car_id] = oracle(car_id)
        del pending[car_id]

        if objective == "best" and len(training_bounds) == len(goals):
            if loss(inspected[car_id], training_bounds) == 0.0:
                break

    final_bounds = training_bounds if train else goal_bounds(list(inspected.values()))
    selected_id = min(inspected, key=lambda car_id: (loss(inspected[car_id], final_bounds), car_id))
    return {"selected_id": selected_id, "inspected_ids": list(inspected)}
