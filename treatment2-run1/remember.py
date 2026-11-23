def remember(train, k=10):
    """Return the IDs of the k best cars and the k worst cars."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = []
    for column in ("Lbs-", "Acc+", "Mpg+"):
        low = min(car[column] for car in train)
        high = max(car[column] for car in train)
        if high != low:
            target = low if column.endswith("-") else high
            goals.append((column, target, high - low))

    def distance_squared(car):
        return sum(
            ((car[column] - target) / span) ** 2
            for column, target, span in goals
        )

    ranked = sorted(train, key=distance_squared)
    return {
        "best_ids": [car["car_id"] for car in ranked[:k]],
        "worst_ids": [car["car_id"] for car in ranked[::-1][:k]],
    }