def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = []
    for goal in goals:
        low = min(car[goal] for car in train)
        high = max(car[goal] for car in train)
        if high > low:
            bounds.append((goal, low, high))

    # Give each varying goal equal weight after scaling it to [0, 1].
    # A score of 1 on any goal represents its most desirable observed value.
    ranked = []
    for car in train:
        score = 0.0
        for goal, low, high in bounds:
            if goal.endswith("-"):
                score += (high - car[goal]) / (high - low)
            else:
                score += (car[goal] - low) / (high - low)
        ranked.append((score, car["car_id"]))

    ranked.sort()
    return {
        "best_ids": [car_id for _, car_id in ranked[-k:][::-1]],
        "worst_ids": [car_id for _, car_id in ranked[:k]],
    }
