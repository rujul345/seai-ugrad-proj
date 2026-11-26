import ezr


def remember(train, k=10):
    """Return the k best and k worst car IDs on the three goals."""
    if k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ["Lbs-", "Acc+", "Mpg+"]
    table = ezr.Tbl([goals] + [[car[goal] for goal in goals] for car in train])
    scores = [
        (ezr.ydist(table, row), car["car_id"])
        for car, row in zip(train, table.rows)
    ]
    scores.sort(key=lambda item: item[0])

    return {
        "best_ids": [car_id for _, car_id in scores[:k]],
        "worst_ids": [car_id for _, car_id in scores[::-1][:k]],
    }
