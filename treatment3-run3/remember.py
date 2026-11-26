def remember(train, k=10):
    """Return up to k best and worst car IDs, ranked on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = []
    for column in ("Lbs-", "Acc+", "Mpg+"):
        low = min(car[column] for car in train)
        high = max(car[column] for car in train)
        if high > low:
            ideal = low if column.endswith("-") else high
            goals.append((column, ideal, high - low))

    # Rank by squared distance from the ideal, with equal weight per goal.
    scored = [
        (
            sum(((car[column] - ideal) / span) ** 2
                for column, ideal, span in goals),
            car["car_id"],
        )
        for car in train
    ]
    best = sorted(scored)
    worst = sorted(scored, key=lambda entry: (-entry[0], entry[1]))

    return {
        "best_ids": [car_id for _, car_id in best[:k]],
        "worst_ids": [car_id for _, car_id in worst[:k]],
    }
