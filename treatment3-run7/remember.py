def remember(train, k=10):
    """Return the car IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = {}
    for goal in goals:
        values = [car[goal] for car in train]
        bounds[goal] = (min(values), max(values))

    scores = []
    for car in train:
        squared_distance = 0.0
        for goal in goals:
            low, high = bounds[goal]
            if high == low:
                continue
            gap = car[goal] - low if goal.endswith("-") else high - car[goal]
            squared_distance += (gap / (high - low)) ** 2
        scores.append((squared_distance, car["car_id"]))

    scores.sort()
    return {
        "best_ids": [car_id for _, car_id in scores[:k]],
        "worst_ids": [car_id for _, car_id in scores[::-1][:k]],
    }
