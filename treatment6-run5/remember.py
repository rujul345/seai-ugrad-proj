import ezr


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars, most extreme first."""
    if k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ["Lbs-", "Acc+", "Mpg+"]
    rows = [[car[goal] for goal in goals] for car in train]
    table = ezr.Tbl([goals, *rows])

    ranked = sorted(
        zip(train, rows),
        key=lambda pair: ezr.ydist(table, pair[1]),
    )
    return {
        "best_ids": [car["car_id"] for car, _ in ranked[:k]],
        "worst_ids": [car["car_id"] for car, _ in ranked[:-k-1:-1]],
    }
