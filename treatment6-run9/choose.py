import ezr
from guess import guess


def choose(train, candidates, budget, objective, oracle):
    """Test-drive promising candidates and return the strongest measured result."""
    limit = min(budget, len(candidates))
    if limit < 1:
        raise ValueError("choose requires a candidate and at least one test drive")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    features = ("Clndrs", "Volume", "Model", "origin")
    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1
    pending = {car["car_id"]: car for car in candidates}
    known = list(train)
    measured = {}
    inspected_ids = []

    # Keep measured scores comparable as new labels arrive.
    scale = ezr.Tbl([goals, *([car[goal] for goal in goals] for car in known)])

    for _ in range(limit):
        if len(pending) == 1 or not known:
            car_id = next(iter(pending))
        else:
            queries = list(pending.values())
            predictions = []
            for goal in goals:
                # The existing neighbor predictor reads its numeric target as MPG.
                reference = [
                    {**{name: car[name] for name in features}, "Mpg+": car[goal]}
                    for car in known
                ]
                predictions.append(guess(reference, queries)["mpg"])

            car_id = min(
                (
                    direction * ezr.ydist(scale, values),
                    car["car_id"],
                )
                for car, values in zip(queries, zip(*predictions))
            )[1]

        car = pending.pop(car_id)
        result = oracle(car_id)
        inspected_ids.append(car_id)
        row = [result[goal] for goal in goals]
        if not known:
            ezr.addRow(scale, row)
        measured[car_id] = direction * ezr.ydist(scale, row)
        known.append({**car, **{goal: result[goal] for goal in goals}})

    return {
        "selected_id": min(inspected_ids, key=lambda car_id: (measured[car_id], car_id)),
        "inspected_ids": inspected_ids,
    }
