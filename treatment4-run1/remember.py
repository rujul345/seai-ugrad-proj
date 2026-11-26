import math


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = {
        goal: (min(car[goal] for car in train), max(car[goal] for car in train))
        for goal in goals
    }

    def distance_from_ideal(car):
        gaps = []
        for goal in goals:
            low, high = bounds[goal]
            if high == low:
                continue
            gap = car[goal] - low if goal.endswith("-") else high - car[goal]
            gaps.append(gap / (high - low))
        return math.hypot(*gaps)

    scored = [(distance_from_ideal(car), car["car_id"]) for car in train]
    best = sorted(scored)[:k]
    worst = sorted(scored, key=lambda item: (-item[0], item[1]))[:k]
    return {
        "best_ids": [car_id for _, car_id in best],
        "worst_ids": [car_id for _, car_id in worst],
    }
