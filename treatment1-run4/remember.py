def remember(train, k=10):
    """Return the IDs of the k best and k worst cars by overall goal score."""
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
        return sum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in scales
        )

    scored = [(distance_squared(car), car["car_id"]) for car in train]
    best = sorted(scored)
    worst = sorted(scored, key=lambda entry: (-entry[0], entry[1]))

    return {
        "best_ids": [car_id for _, car_id in best[:k]],
        "worst_ids": [car_id for _, car_id in worst[:k]],
    }
