def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = [
        (min(car[goal] for car in train), max(car[goal] for car in train))
        for goal in goals
    ]

    def distance_to_ideal(car):
        distance = 0.0
        for goal, (low, high) in zip(goals, bounds):
            if high == low:
                continue
            gap = car[goal] - low if goal.endswith("-") else high - car[goal]
            distance += (gap / (high - low)) ** 2
        return distance

    ranked = sorted(train, key=distance_to_ideal)
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in reversed(ranked[-k:])],
    }
