from guess import guess


def choose(train, candidates, budget, objective, oracle):
    """Test-drive promising candidates and select an observed extreme."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    remaining = {car["car_id"]: car for car in candidates}
    if budget <= 0 or not remaining:
        raise ValueError("choose requires a candidate and a positive budget")

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    worst = objective == "worst"

    def goal_ranges(cars):
        ranges = []
        for goal, maximize in goals:
            low = min(car[goal] for car in cars)
            high = max(car[goal] for car in cars)
            if high > low:
                ideal = high if maximize else low
                ranges.append((goal, ideal, high - low))
        return ranges

    def distance_squared(values, ranges):
        return sum(
            ((values[goal] - ideal) / span) ** 2
            for goal, ideal, span in ranges
        )

    def rank_key(car_id, distance):
        # Match remember's ordering at both extremes, including ties.
        return (-distance, -car_id) if worst else (distance, car_id)

    ranges = goal_ranges(train) if train else []
    pool = list(remaining.values())
    predicted = [{} for _ in pool]

    for goal, _, _ in ranges:
        # Reuse guess's feature encoding and regressor with each goal as target.
        examples = (
            train if goal == "Mpg+"
            else [dict(car, **{"Mpg+": car[goal]}) for car in train]
        )
        for values, prediction in zip(predicted, guess(examples, pool)["mpg"]):
            values[goal] = prediction

    ranked = sorted(
        zip(pool, predicted),
        key=lambda item: rank_key(
            item[0]["car_id"], distance_squared(item[1], ranges)
        ),
    )

    inspected = {}
    for car, _ in ranked[:budget]:
        car_id = car["car_id"]
        inspected[car_id] = oracle(car_id)

    if not train:
        ranges = goal_ranges(inspected.values())

    selected_id = min(
        inspected,
        key=lambda car_id: rank_key(
            car_id, distance_squared(inspected[car_id], ranges)
        ),
    )
    return {"selected_id": selected_id, "inspected_ids": list(inspected)}
