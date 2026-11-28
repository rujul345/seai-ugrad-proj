def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    ideals = []
    for goal in goals:
        values = [car[goal] for car in train]
        low, high = min(values), max(values)
        ideals.append((goal, low if goal.endswith("-") else high, high - low))

    def distance_squared(car):
        # Give each goal equal weight after scaling it to the training range.
        return sum(
            ((car[goal] - ideal) / span) ** 2
            for goal, ideal, span in ideals
            if span
        )

    ranked = sorted(train, key=lambda car: (distance_squared(car), car["car_id"]))
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in reversed(ranked[-k:])],
    }
