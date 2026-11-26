import ezr


def remember(train, k=10):
    """Return the best and worst car IDs in order of overall goal performance."""
    if k <= 0 or not train:
        return {"best_ids": [], "worst_ids": []}

    goals = ["Lbs-", "Acc+", "Mpg+"]
    cars = sorted(train, key=lambda car: car["car_id"])
    table = ezr.Tbl([goals] + [[car[goal] for goal in goals] for car in cars])

    # Use distance from the ideal for both rankings and break ties by car ID.
    scores = [
        (ezr.ydist(table, row), car["car_id"])
        for car, row in zip(cars, table.rows)
    ]
    best = sorted(scores)[:k]
    worst = sorted(scores, key=lambda entry: (-entry[0], entry[1]))[:k]
    return {
        "best_ids": [car_id for _, car_id in best],
        "worst_ids": [car_id for _, car_id in worst],
    }
