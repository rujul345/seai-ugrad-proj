import ezr


def remember(train, k=10):
    """Return the k best and k worst car IDs by overall goal performance."""
    if k <= 0 or not train:
        return {"best_ids": [], "worst_ids": []}

    goals = ("Lbs-", "Acc+", "Mpg+")
    rows = [[car[goal] for goal in goals] for car in train]
    table = ezr.Tbl([list(goals), *rows])
    ranked = sorted(
        (ezr.ydist(table, row), car["car_id"])
        for car, row in zip(train, rows)
    )

    return {
        "best_ids": [car_id for _, car_id in ranked[:k]],
        "worst_ids": [car_id for _, car_id in reversed(ranked[-k:])],
    }
