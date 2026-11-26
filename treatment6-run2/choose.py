import random

import ezr
from guess import guess


def choose(train, candidates, budget, objective, oracle):
    """Use measured goals to select the best or worst inspected candidate."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    remaining = {car["car_id"]: car for car in candidates}
    limit = min(budget, len(remaining))
    if limit <= 0:
        raise ValueError("selection requires a candidate and a positive budget")

    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1
    reference = list(train)
    inspected_ids = []
    measured = {}

    # With no training cars, use a small random sample to establish the scale.
    if not reference:
        for car_id in random.sample(list(remaining), min(4, limit)):
            car = remaining.pop(car_id)
            labeled = {**car, **oracle(car_id)}
            inspected_ids.append(car_id)
            measured[car_id] = labeled
            reference.append(labeled)

    table = ezr.Tbl([list(goals), *([car[goal] for goal in goals] for car in reference)])

    def score(car):
        return ezr.ydist(table, [car[goal] for goal in goals])

    # The neighbor predictor reads its target from Mpg+. Supply the overall
    # goal distance in that slot on copies of the labeled cars.
    examples = [{**car, "Mpg+": score(car)} for car in reference]

    while len(inspected_ids) < limit:
        pool = list(remaining.values())
        predictions = guess(examples, pool)["mpg"]
        index = min(
            range(len(pool)),
            key=lambda i: (direction * predictions[i], pool[i]["car_id"]),
        )
        car_id = pool[index]["car_id"]
        car = remaining.pop(car_id)
        labeled = {**car, **oracle(car_id)}
        inspected_ids.append(car_id)
        measured[car_id] = labeled
        examples.append({**labeled, "Mpg+": score(labeled)})

    selected_id = min(
        inspected_ids,
        key=lambda car_id: (direction * score(measured[car_id]), car_id),
    )
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
