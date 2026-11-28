import ezr


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars by goal distance."""
    goals = ["Lbs-", "Acc+", "Mpg+"]
    rows = [[car[goal] for goal in goals] for car in train]
    table = ezr.Tbl([goals, *rows])
    scores = [
        (ezr.ydist(table, row), car["car_id"])
        for car, row in zip(train, rows)
    ]

    limit = max(0, k)
    best = sorted(scores, key=lambda item: item[0])[:limit]
    worst = sorted(scores, key=lambda item: item[0], reverse=True)[:limit]
    return {
        "best_ids": [car_id for _, car_id in best],
        "worst_ids": [car_id for _, car_id in worst],
    }
