from math import sqrt


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars, in rank order."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = [
        (min(car[goal] for car in train), max(car[goal] for car in train))
        for goal in goals
    ]

    def score(car):
        distance_to_best = 0.0
        distance_to_worst = 0.0
        for goal, (low, high) in zip(goals, bounds):
            if low == high:
                continue
            value = (car[goal] - low) / (high - low)
            if goal.endswith("-"):
                value = 1.0 - value
            distance_to_best += (1.0 - value) ** 2
            distance_to_worst += value ** 2

        best = sqrt(distance_to_best)
        worst = sqrt(distance_to_worst)
        return worst / (best + worst) if best + worst else 0.5

    ranked = [(score(car), car["car_id"]) for car in train]
    best = sorted(ranked, key=lambda entry: (-entry[0], entry[1]))
    worst = sorted(ranked)
    return {
        "best_ids": [car_id for _, car_id in best[:k]],
        "worst_ids": [car_id for _, car_id in worst[:k]],
    }
