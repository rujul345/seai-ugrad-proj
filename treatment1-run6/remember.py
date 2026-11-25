def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    ranges = []
    for goal in goals:
        values = [car[goal] for car in train]
        low, high = min(values), max(values)
        if high > low:
            ideal = low if goal.endswith("-") else high
            ranges.append((goal, ideal, high - low))

    def score(car):
        # Squared distance to the ideal gives each goal equal weight
        # after normalization and penalizes large shortfalls.
        return sum(
            ((car[goal] - ideal) / span) ** 2
            for goal, ideal, span in ranges
        )

    ranked = sorted(train, key=lambda car: (score(car), car["car_id"]))
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in reversed(ranked[-k:])],
    }
