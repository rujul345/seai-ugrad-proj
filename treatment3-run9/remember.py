import math


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    bounds = []
    for name, maximize in goals:
        values = [car[name] for car in train]
        low, high = min(values), max(values)
        if high > low:
            bounds.append((name, maximize, low, high))

    def distance_to_ideal(car):
        # Normalize each goal to give it equal weight. Squaring the
        # shortfalls penalizes a car that performs poorly on any one goal.
        shortfalls = (
            ((high - car[name]) if maximize else (car[name] - low))
            / (high - low)
            for name, maximize, low, high in bounds
        )
        return math.fsum(shortfall ** 2 for shortfall in shortfalls)

    ranked = sorted((distance_to_ideal(car), car["car_id"]) for car in train)
    return {
        "best_ids": [car_id for _, car_id in ranked[:k]],
        "worst_ids": [car_id for _, car_id in reversed(ranked[-k:])],
    }
