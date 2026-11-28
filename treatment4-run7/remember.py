def remember(train, k=10):
    """train: cars, all columns known. Return
    {"best_ids": [...], "worst_ids": [...]}: the car_ids of the k cars judged
    best overall on the three goals (best first), and of the k cars judged
    worst (worst first).
    """
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = []
    for column in ("Lbs-", "Acc+", "Mpg+"):
        low = min(car[column] for car in train)
        high = max(car[column] for car in train)
        if high != low:
            ideal = low if column.endswith("-") else high
            goals.append((column, ideal, high - low))

    ranked = []
    for car in train:
        # Equal-weight squared distance from the ideal on normalized goals.
        distance = sum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in goals
        )
        ranked.append((distance, car["car_id"]))

    ranked.sort()
    return {
        "best_ids": [car_id for _, car_id in ranked[:k]],
        "worst_ids": [car_id for _, car_id in reversed(ranked[-k:])],
    }
