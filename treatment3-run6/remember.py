def remember(train, k=10):
    """Return the IDs of the best and worst cars across the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    bounds = []
    for name, maximize in goals:
        low = min(car[name] for car in train)
        high = max(car[name] for car in train)
        if low != high:
            ideal = high if maximize else low
            bounds.append((name, ideal, high - low))

    def distance_squared(car):
        # Give each goal equal weight after scaling it to its observed range.
        return sum(
            ((car[name] - ideal) / span) ** 2
            for name, ideal, span in bounds
        )

    ranked = [(distance_squared(car), car["car_id"]) for car in train]
    best = sorted(ranked)[:k]
    worst = sorted(ranked, key=lambda entry: (-entry[0], entry[1]))[:k]
    return {
        "best_ids": [car_id for _, car_id in best],
        "worst_ids": [car_id for _, car_id in worst],
    }
