def remember(train, k=10):
    """Return the IDs of the k best and k worst cars, ranked by their goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    scales = []
    for name, maximize in goals:
        low = min(car[name] for car in train)
        high = max(car[name] for car in train)
        if high != low:
            ideal = high if maximize else low
            scales.append((name, ideal, high - low))

    def distance_squared(car):
        # Give each goal equal weight after scaling it to the observed range.
        return sum(
            ((car[name] - ideal) / span) ** 2
            for name, ideal, span in scales
        )

    scores = [(distance_squared(car), car["car_id"]) for car in train]
    best = sorted(scores)
    worst = sorted(scores, key=lambda entry: (-entry[0], entry[1]))
    return {
        "best_ids": [car_id for _, car_id in best[:k]],
        "worst_ids": [car_id for _, car_id in worst[:k]],
    }
