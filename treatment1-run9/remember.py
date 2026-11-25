def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = []
    for goal in goals:
        values = [car[goal] for car in train]
        bounds.append((goal, min(values), max(values)))

    def distance_squared(car):
        # Measure distance from the lightest, quickest, most economical ideal.
        total = 0.0
        for goal, low, high in bounds:
            if high == low:
                continue
            gap = car[goal] - low if goal.endswith("-") else high - car[goal]
            total += (gap / (high - low)) ** 2
        return total

    ranked = sorted((distance_squared(car), car["car_id"]) for car in train)
    return {
        "best_ids": [car_id for _, car_id in ranked[:k]],
        "worst_ids": [car_id for _, car_id in ranked[::-1][:k]],
    }
