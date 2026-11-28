import ezr


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars, in rank order."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ["Lbs-", "Acc+", "Mpg+"]
    rows = [[car[goal] for goal in goals] for car in train]
    table = ezr.Tbl([goals, *rows])
    ranked_ids = [
        car_id
        for _, car_id in sorted(
            (ezr.ydist(table, row), car["car_id"])
            for car, row in zip(train, rows)
        )
    ]

    return {
        "best_ids": ranked_ids[:k],
        "worst_ids": ranked_ids[-k:][::-1],
    }
