import ezr


def remember(train, k=10):
    """Return the k best and k worst car IDs in performance order."""
    goals = ["Lbs-", "Acc+", "Mpg+"]
    rows = [[car[goal] for goal in goals] + [car["car_id"]] for car in train]
    table = ezr.Tbl([goals + ["car_idX"], *rows])
    ranked = sorted(table.rows, key=lambda row: ezr.ydist(table, row))
    count = max(0, k)
    return {
        "best_ids": [row[-1] for row in ranked[:count]],
        "worst_ids": [row[-1] for row in ranked[::-1][:count]],
    }
