def remember(train, k=10):
    """Return the IDs of the k best and k worst cars, most extreme first."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    scales = []
    for column, maximize in goals:
        low = min(car[column] for car in train)
        high = max(car[column] for car in train)
        if high > low:
            ideal = high if maximize else low
            scales.append((column, ideal, high - low))

    def distance_squared(car):
        # All goals have equal weight after scaling to their observed ranges.
        return sum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in scales
        )

    ranked = sorted(train, key=lambda car: (distance_squared(car), car["car_id"]))
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in ranked[:-k - 1:-1]],
    }
