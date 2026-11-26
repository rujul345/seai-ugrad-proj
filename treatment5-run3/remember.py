import ezr


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars, each extreme first."""
    if k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ["Lbs-", "Acc+", "Mpg+"]
    rows = [[car[goal] for goal in goals] for car in train]
    table = ezr.Tbl([goals, *rows])
    scores = [
        (ezr.ydist(table, row), car["car_id"])
        for car, row in zip(train, table.rows)
    ]
    scores.sort()

    return {
        "best_ids": [car_id for _, car_id in scores[:k]],
        "worst_ids": [car_id for _, car_id in reversed(scores[-k:])],
    }
