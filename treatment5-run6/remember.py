import ezr


def remember(train, k=10):
    """Return the IDs of the best and worst cars by overall goal performance."""
    if k <= 0 or not train:
        return {"best_ids": [], "worst_ids": []}

    goals = ["Lbs-", "Acc+", "Mpg+"]
    table = ezr.Tbl([goals] + [[car[goal] for goal in goals] for car in train])
    ranked = sorted(
        (ezr.ydist(table, row), car["car_id"])
        for car, row in zip(train, table.rows)
    )
    return {
        "best_ids": [car_id for _, car_id in ranked[:k]],
        "worst_ids": [car_id for _, car_id in ranked[:-k-1:-1]],
    }
