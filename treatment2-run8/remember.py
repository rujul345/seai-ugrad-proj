def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = []
    for goal in goals:
        values = [car[goal] for car in train]
        low, high = min(values), max(values)
        if low != high:
            ideal = low if goal.endswith("-") else high
            bounds.append((goal, ideal, high - low))

    def distance_squared(car):
        return sum(
            ((car[goal] - ideal) / span) ** 2
            for goal, ideal, span in bounds
        )

    scores = [(distance_squared(car), car["car_id"]) for car in train]
    best = sorted(scores)[:k]
    worst = sorted(scores, key=lambda pair: (-pair[0], pair[1]))[:k]
    return {
        "best_ids": [car_id for _, car_id in best],
        "worst_ids": [car_id for _, car_id in worst],
    }
