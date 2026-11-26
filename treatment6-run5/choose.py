import ezr
from guess import guess


def choose(train, candidates, budget, objective, oracle):
    """Prioritize predicted extremes and select by the measured goal values."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    limit = min(budget, len(candidates))
    if limit < 1:
        raise ValueError("choose requires at least one candidate and one test drive")

    goals = ("Lbs-", "Acc+", "Mpg+")
    reverse = objective == "worst"

    if train:
        table = ezr.Tbl([list(goals), *([car[goal] for goal in goals] for car in train)])
        predictions = []
        for goal in goals:
            # The neighbor model uses Mpg+ as the name of its numeric target.
            examples = (
                train if goal == "Mpg+"
                else [{**car, "Mpg+": car[goal]} for car in train]
            )
            predictions.append(guess(examples, candidates)["mpg"])

        ranked = sorted(
            zip(candidates, zip(*predictions)),
            key=lambda pair: ezr.ydist(table, pair[1]),
            reverse=reverse,
        )
        inspection_order = [car["car_id"] for car, _ in ranked[:limit]]
    else:
        inspection_order = [car["car_id"] for car in candidates[:limit]]

    measured = []
    for car_id in inspection_order:
        result = oracle(car_id)
        measured.append([result[goal] for goal in goals])

    if not train:
        table = ezr.Tbl([list(goals), *measured])

    select = max if reverse else min
    selected_index = select(
        range(len(measured)),
        key=lambda index: ezr.ydist(table, measured[index]),
    )
    return {
        "selected_id": inspection_order[selected_index],
        "inspected_ids": inspection_order,
    }
