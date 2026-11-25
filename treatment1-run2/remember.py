def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = []
    for goal in goals:
        low = min(car[goal] for car in train)
        high = max(car[goal] for car in train)
        bounds.append((goal, high if goal.endswith("+") else low, high - low))

    def distance_squared(car):
        return sum(
            ((car[goal] - ideal) / span) ** 2
            for goal, ideal, span in bounds
            if span
        )

    # Give each goal equal weight after scaling it to its observed range.
    ranked = sorted((distance_squared(car), car["car_id"]) for car in train)
    return {
        "best_ids": [car_id for _, car_id in ranked[:k]],
        "worst_ids": [car_id for _, car_id in reversed(ranked[-k:])],
    }
