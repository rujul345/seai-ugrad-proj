import ezr


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars by goal distance."""
    if k <= 0 or not train:
        return {"best_ids": [], "worst_ids": []}

    goals = ["Lbs-", "Acc+", "Mpg+"]
    table = ezr.Tbl([goals] + [[car[goal] for goal in goals] for car in train])
    scored = [
        (ezr.ydist(table, row), car["car_id"])
        for car, row in zip(train, table.rows)
    ]

    best = sorted(scored)[:k]
    worst = sorted(scored, key=lambda item: (-item[0], item[1]))[:k]
    return {
        "best_ids": [car_id for _, car_id in best],
        "worst_ids": [car_id for _, car_id in worst],
    }
