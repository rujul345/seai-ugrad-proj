def remember(train, k=10):
    """train: cars, all columns known. Return the best and worst car IDs."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    ranges = []
    for name, maximize in goals:
        low = min(car[name] for car in train)
        high = max(car[name] for car in train)
        if high > low:
            ideal = high if maximize else low
            ranges.append((name, ideal, high - low))

    def distance_squared(car):
        return sum(
            ((car[name] - ideal) / span) ** 2
            for name, ideal, span in ranges
        )

    scores = [(distance_squared(car), car["car_id"]) for car in train]
    best = sorted(scores)[:k]
    worst = sorted(scores, key=lambda pair: (-pair[0], pair[1]))[:k]

    return {
        "best_ids": [car_id for _, car_id in best],
        "worst_ids": [car_id for _, car_id in worst],
    }
