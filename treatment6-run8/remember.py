import ezr


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars, in rank order."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    rows = [["Lbs-", "Acc+", "Mpg+", "CarIdX"]]
    rows.extend(
        [car["Lbs-"], car["Acc+"], car["Mpg+"], car["car_id"]]
        for car in train
    )
    table = ezr.Tbl(rows)
    ranked = sorted(table.rows, key=lambda row: ezr.ydist(table, row))

    return {
        "best_ids": [row[3] for row in ranked[:k]],
        "worst_ids": [row[3] for row in ranked[:-k - 1:-1]],
    }
