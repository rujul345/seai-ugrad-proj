def remember(train, k=10):
    """Return the best and worst car IDs in order of overall goal performance."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    scales = []
    for goal in goals:
        low = min(car[goal] for car in train)
        high = max(car[goal] for car in train)
        if high > low:
            ideal = low if goal.endswith("-") else high
            scales.append((goal, ideal, high - low))

    def distance_squared(car):
        return sum(
            ((car[goal] - ideal) / span) ** 2
            for goal, ideal, span in scales
        )

    ranked = sorted(
        (distance_squared(car), car["car_id"]) for car in train
    )
    return {
        "best_ids": [car_id for _, car_id in ranked[:k]],
        "worst_ids": [car_id for _, car_id in ranked[:-k-1:-1]],
    }
