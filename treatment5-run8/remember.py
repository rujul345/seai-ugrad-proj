import ezr


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ["Lbs-", "Acc+", "Mpg+"]
    rows = [[car[goal] for goal in goals] for car in train]
    table = ezr.Tbl([goals, *rows])

    scored = [
        (ezr.ydist(table, row), car["car_id"])
        for car, row in zip(train, table.rows)
    ]
    best = sorted(scored, key=lambda item: (item[0], item[1]))
    worst = sorted(scored, key=lambda item: (-item[0], item[1]))

    return {
        "best_ids": [car_id for _, car_id in best[:k]],
        "worst_ids": [car_id for _, car_id in worst[:k]],
    }
