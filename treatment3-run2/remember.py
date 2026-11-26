def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = {
        goal: (min(car[goal] for car in train), max(car[goal] for car in train))
        for goal in goals
    }

    def distance_from_ideal(car):
        # Normalize each goal so that all three have equal weight.
        squared_distance = 0.0
        for goal in goals:
            low, high = bounds[goal]
            if high == low:
                continue
            shortfall = car[goal] - low if goal.endswith("-") else high - car[goal]
            squared_distance += (shortfall / (high - low)) ** 2
        return squared_distance

    ranked = sorted(train, key=lambda car: (distance_from_ideal(car), car["car_id"]))
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in ranked[:-k - 1:-1]],
    }
