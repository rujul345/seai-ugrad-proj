from math import dist


def remember(train, k=10):
    """Return the IDs of the best and worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    bounds = []
    for goal in goals:
        low = min(car[goal] for car in train)
        high = max(car[goal] for car in train)
        bounds.append((goal, low, high - low))

    # Measure each car's distance from the ideal across equally scaled goals.
    def distance_from_ideal(car):
        gaps = []
        for goal, low, span in bounds:
            if span == 0:
                continue
            normalized = (car[goal] - low) / span
            gaps.append(normalized if goal.endswith("-") else 1 - normalized)
        return dist(gaps, [0.0] * len(gaps))

    ranked = sorted(train, key=lambda car: (distance_from_ideal(car), car["car_id"]))
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in ranked[-k:][::-1]],
    }
