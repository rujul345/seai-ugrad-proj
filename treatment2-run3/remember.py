def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = {}
    for goal in goals:
        values = [car[goal] for car in train]
        bounds[goal] = (min(values), max(values))

    def distance_squared(car):
        # Equal-weight squared distance from the ideal car, after scaling.
        total = 0.0
        for goal in goals:
            low, high = bounds[goal]
            if high == low:
                continue

            value = car[goal]
            gap = value - low if goal.endswith("-") else high - value
            total += (gap / (high - low)) ** 2
        return total

    ranked = sorted(train, key=lambda car: (distance_squared(car), car["car_id"]))
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in reversed(ranked[-k:])],
    }
