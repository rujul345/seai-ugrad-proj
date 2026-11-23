def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    bounds = [
        (min(car[name] for car in train), max(car[name] for car in train))
        for name, _ in goals
    ]

    scored = []
    for car in train:
        distance = 0.0
        for (name, maximize), (low, high) in zip(goals, bounds):
            if low == high:
                continue
            gap = high - car[name] if maximize else car[name] - low
            distance += (gap / (high - low)) ** 2
        scored.append((distance, car["car_id"]))

    best = sorted(scored)
    worst = sorted(scored, key=lambda pair: (-pair[0], pair[1]))
    return {
        "best_ids": [car_id for _, car_id in best[:k]],
        "worst_ids": [car_id for _, car_id in worst[:k]],
    }