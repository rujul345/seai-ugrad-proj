import ezr

from guess import guess


def choose(train, candidates, budget, objective, oracle):
    """Rank candidates by predicted goals and select using measured goals."""
    limit = min(budget, len(candidates))
    if limit < 1:
        raise ValueError("choose requires at least one candidate and one test drive")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    goals = ("Lbs-", "Acc+", "Mpg+")
    worst = objective == "worst"
    reference = ezr.Tbl(
        [list(goals)] + [[car[goal] for goal in goals] for car in train]
    )
    ranked = candidates
    if train and limit < len(candidates):
        # Reuse the feature-distance predictor with each goal as its target.
        predictions = []
        for goal in goals:
            examples = train if goal == "Mpg+" else [
                dict(car, **{"Mpg+": car[goal]}) for car in train
            ]
            predictions.append(guess(examples, candidates)["mpg"])

        ranked = [
            car
            for car, _ in sorted(
                zip(candidates, zip(*predictions)),
                key=lambda entry: ezr.ydist(reference, entry[1]),
                reverse=worst,
            )
        ]

    inspected_ids = []
    measured = []
    for car in ranked[:limit]:
        car_id = car["car_id"]
        result = oracle(car_id)
        inspected_ids.append(car_id)
        measured.append([result[goal] for goal in goals])

    if not train:
        reference = ezr.Tbl([list(goals)] + measured)

    select = max if worst else min
    selected = select(
        range(len(measured)), key=lambda i: ezr.ydist(reference, measured[i])
    )
    return {"selected_id": inspected_ids[selected], "inspected_ids": inspected_ids}
