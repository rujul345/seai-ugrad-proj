def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    bounds = []
    for column, maximize in goals:
        low = min(car[column] for car in train)
        high = max(car[column] for car in train)
        if high > low:
            ideal = high if maximize else low
            bounds.append((column, ideal, high - low))

    def distance_to_ideal(car):
        # Squared Euclidean distance gives each normalized goal equal weight.
        return sum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in bounds
        )

    ranked = sorted(
        (distance_to_ideal(car), car["car_id"]) for car in train
    )
    worst = sorted(ranked, key=lambda entry: (-entry[0], entry[1]))
    return {
        "best_ids": [car_id for _, car_id in ranked[:k]],
        "worst_ids": [car_id for _, car_id in worst[:k]],
    }
