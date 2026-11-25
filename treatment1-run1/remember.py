def remember(train, k=10):
    """Return the IDs of the k best and k worst cars by overall goal performance."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    bounds = []
    for column, maximize in goals:
        values = [car[column] for car in train]
        low, high = min(values), max(values)
        if low != high:
            ideal = high if maximize else low
            bounds.append((column, ideal, high - low))

    def distance(car):
        # Squared Euclidean distance to the ideal, with each goal on a 0–1 scale.
        return sum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in bounds
        )

    ranked = sorted(train, key=lambda car: (distance(car), car["car_id"]))
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in reversed(ranked[-k:])],
    }
