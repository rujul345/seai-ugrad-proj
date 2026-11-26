def remember(train, k=10):
    """Return the IDs of the k best and k worst cars across the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = [
        (min(car[goal] for car in train), max(car[goal] for car in train))
        for goal in goals
    ]

    def distance_from_ideal(car):
        distance_squared = 0.0
        for goal, (low, high) in zip(goals, bounds):
            if low == high:
                continue
            gap = car[goal] - low if goal.endswith("-") else high - car[goal]
            distance_squared += (gap / (high - low)) ** 2
        return distance_squared

    ranked = sorted(train, key=lambda car: (distance_from_ideal(car), car["car_id"]))
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in reversed(ranked[-k:])],
    }
