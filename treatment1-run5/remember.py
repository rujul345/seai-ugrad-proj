def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    scales = []
    for goal in goals:
        low = min(car[goal] for car in train)
        high = max(car[goal] for car in train)
        if high != low:
            ideal = low if goal.endswith("-") else high
            scales.append((goal, ideal, high - low))

    def distance_squared(car):
        return sum(
            ((car[goal] - ideal) / span) ** 2
            for goal, ideal, span in scales
        )

    # Rank by distance from the ideal after scaling each goal to unit range.
    ranked = sorted(train, key=lambda car: (distance_squared(car), car["car_id"]))
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in ranked[-k:][::-1]],
    }
