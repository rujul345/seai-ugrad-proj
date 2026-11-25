def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = []
    for column, maximize in (("Lbs-", False), ("Acc+", True), ("Mpg+", True)):
        low = min(car[column] for car in train)
        high = max(car[column] for car in train)
        if high > low:
            ideal = high if maximize else low
            goals.append((column, ideal, high - low))

    def squared_distance_from_ideal(car):
        return sum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in goals
        )

    scored = [(squared_distance_from_ideal(car), car["car_id"]) for car in train]
    best = sorted(scored)[:k]
    worst = sorted(scored, key=lambda entry: (-entry[0], entry[1]))[:k]
    return {
        "best_ids": [car_id for _, car_id in best],
        "worst_ids": [car_id for _, car_id in worst],
    }
