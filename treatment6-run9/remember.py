import ezr


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars across the three goals."""
    goals = ("Lbs-", "Acc+", "Mpg+")
    rows = [[car[goal] for goal in goals] for car in train]
    table = ezr.Tbl([goals, *rows])

    ranked = [
        (ezr.ydist(table, row), car["car_id"])
        for car, row in zip(train, table.rows)
    ]
    count = max(0, k)
    best = sorted(ranked)
    worst = sorted(ranked, key=lambda entry: (-entry[0], entry[1]))

    return {
        "best_ids": [car_id for _, car_id in best[:count]],
        "worst_ids": [car_id for _, car_id in worst[:count]],
    }
