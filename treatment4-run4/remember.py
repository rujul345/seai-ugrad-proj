def remember(train, k=10):
    """Return up to k car IDs per list, ordered from each performance extreme."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goal_ranges = []
    for goal, maximize in (("Lbs-", False), ("Acc+", True), ("Mpg+", True)):
        low = min(car[goal] for car in train)
        high = max(car[goal] for car in train)
        if high > low:
            ideal = high if maximize else low
            goal_ranges.append((goal, ideal, high - low))

    def distance_squared(car):
        return sum(
            ((car[goal] - ideal) / span) ** 2
            for goal, ideal, span in goal_ranges
        )

    # Min-max scaling gives each goal equal weight in the distance to ideal.
    ranked = sorted(train, key=lambda car: (distance_squared(car), car["car_id"]))
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in ranked[::-1][:k]],
    }
