def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = []
    for goal in goals:
        low = min(car[goal] for car in train)
        high = max(car[goal] for car in train)
        bounds.append((goal, low, high))

    ranked = []
    for car in train:
        distance_squared = 0.0
        for goal, low, high in bounds:
            span = high - low
            if span:
                gap = car[goal] - low if goal.endswith("-") else high - car[goal]
                distance_squared += (gap / span) ** 2
        ranked.append((distance_squared, car["car_id"]))

    ranked.sort()
    return {
        "best_ids": [car_id for _, car_id in ranked[:k]],
        "worst_ids": [car_id for _, car_id in ranked[::-1][:k]],
    }
