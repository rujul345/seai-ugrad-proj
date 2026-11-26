from guess import guess
from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """Inspect promising candidates and select one using its measured goals."""
    ranking_key = {"best": "best_ids", "worst": "worst_ids"}[objective]
    candidates_by_id = {int(car["car_id"]): car for car in candidates}
    drive_count = min(budget, len(candidates_by_id))
    if drive_count < 1:
        raise ValueError("choose requires a candidate and at least one test drive")

    goals = ("Lbs-", "Acc+", "Mpg+")
    pool = list(candidates_by_id.values())
    reference = [
        car for car in train if car["car_id"] not in candidates_by_id
    ]

    if train and len(pool) > drive_count:
        predicted = [dict(car) for car in pool]
        for goal in goals:
            # Reuse guess's feature encoding and regressor for each goal.
            examples = (
                train
                if goal == "Mpg+"
                else [dict(car, **{"Mpg+": car[goal]}) for car in train]
            )
            for car, value in zip(predicted, guess(examples, pool)["mpg"]):
                car[goal] = value

        ranked = remember(reference + predicted, len(reference) + len(pool))
        inspection_order = [
            car_id for car_id in ranked[ranking_key] if car_id in candidates_by_id
        ]
    elif len(pool) > drive_count:
        # With no labels, use engine size as a proxy for weight and economy.
        direction = 1 if objective == "best" else -1
        inspection_order = sorted(
            candidates_by_id,
            key=lambda car_id: (direction * candidates_by_id[car_id]["Volume"], car_id),
        )
    else:
        inspection_order = list(candidates_by_id)

    inspected_ids = inspection_order[:drive_count]
    measured = []
    for car_id in inspected_ids:
        values = oracle(car_id)
        measured.append({"car_id": car_id, **{goal: values[goal] for goal in goals}})

    ranked = remember(reference + measured, len(reference) + len(measured))
    inspected = set(inspected_ids)
    selected_id = next(car_id for car_id in ranked[ranking_key] if car_id in inspected)
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
