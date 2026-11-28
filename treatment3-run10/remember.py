def remember(train, k=10):
    """Return the IDs of the k best and k worst cars across the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    ranges = []
    for column, maximize in goals:
        low = min(car[column] for car in train)
        high = max(car[column] for car in train)
        if low != high:
            ranges.append((column, high if maximize else low, high - low))

    def distance_to_ideal(car):
        # Give each normalized goal equal weight and penalize large shortfalls.
        return sum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in ranges
        )

    ranked = sorted(train, key=lambda car: (distance_to_ideal(car), car["car_id"]))
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in ranked[-k:][::-1]],
    }
