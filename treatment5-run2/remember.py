import ezr


def remember(train, k=10):
    """Return the k best and worst car IDs by overall goal performance."""
    if k <= 0 or not train:
        return {"best_ids": [], "worst_ids": []}

    goals = ["Lbs-", "Acc+", "Mpg+"]
    table = ezr.Tbl([goals] + [[car[goal] for goal in goals] for car in train])
    scores = [
        (ezr.ydist(table, row), car["car_id"])
        for car, row in zip(train, table.rows)
    ]

    best = sorted(scores)[:k]
    worst = sorted(scores, key=lambda item: (-item[0], item[1]))[:k]
    return {
        "best_ids": [car_id for _, car_id in best],
        "worst_ids": [car_id for _, car_id in worst],
    }
