def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = {}
    for goal in goals:
        values = [car[goal] for car in train]
        bounds[goal] = (min(values), max(values))

    def distance_to_ideal(car):
        distance_squared = 0.0
        for goal, (low, high) in bounds.items():
            if high == low:
                continue
            gap = car[goal] - low if goal.endswith("-") else high - car[goal]
            distance_squared += (gap / (high - low)) ** 2
        return distance_squared

    ranked = sorted(train, key=lambda car: (distance_to_ideal(car), car["car_id"]))
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in reversed(ranked[-k:])],
    }
