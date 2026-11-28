import ezr


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars, ordered by goal score."""
    if k <= 0 or not train:
        return {"best_ids": [], "worst_ids": []}

    names = ["Lbs-", "Acc+", "Mpg+", "car_idX"]
    rows = [[car[name] for name in names[:-1]] + [car["car_id"]]
            for car in train]
    table = ezr.Tbl([names, *rows])

    # Rank by distance from the ideal of low weight, high Acc+, and high MPG.
    scored = [(ezr.ydist(table, row), row[-1]) for row in table.rows]
    best = sorted(scored)
    worst = sorted(scored, key=lambda item: (-item[0], item[1]))

    return {
        "best_ids": [car_id for _, car_id in best[:k]],
        "worst_ids": [car_id for _, car_id in worst[:k]],
    }
