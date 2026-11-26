import ezr


def remember(train, k=10):
    """train: cars, all columns known. Return
    {"best_ids": [...], "worst_ids": [...]}: the car_ids of the k cars judged
    best overall on the three goals (best first), and of the k cars judged
    worst (worst first).
    """
    if k <= 0 or not train:
        return {"best_ids": [], "worst_ids": []}

    goals = ["Lbs-", "Acc+", "Mpg+"]
    rows = [[car[goal] for goal in goals] for car in train]
    table = ezr.Tbl([goals, *rows])

    ranked = sorted(
        (ezr.ydist(table, row), car["car_id"])
        for car, row in zip(train, table.rows)
    )
    worst = sorted(ranked, key=lambda entry: -entry[0])

    return {
        "best_ids": [car_id for _, car_id in ranked[:k]],
        "worst_ids": [car_id for _, car_id in worst[:k]],
    }
