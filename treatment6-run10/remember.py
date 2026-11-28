from itertools import chain

import ezr


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars, in rank order."""
    if k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = ["Lbs-", "Acc+", "Mpg+"]
    rows = ([car[name] for name in goals] + [car["car_id"]] for car in train)
    table = ezr.Tbl(chain([goals + ["car_idX"]], rows))

    # Smaller distance to the ideal means better overall performance.
    ranked = sorted(table.rows, key=lambda row: (ezr.ydist(table, row), row[-1]))
    return {
        "best_ids": [row[-1] for row in ranked[:k]],
        "worst_ids": [row[-1] for row in reversed(ranked[-k:])],
    }
