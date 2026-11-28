import ezr
from guess import guess


def choose(train, candidates, budget, objective, oracle):
    """Use measured goals to select the best or worst inspected candidate."""
    if budget < 1 or not candidates:
        raise ValueError("At least one candidate and one test drive are required.")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1
    remaining = sorted(candidates, key=lambda car: car["car_id"])
    inspected = []

    def goal_row(car):
        return [car[name] for name in goals]

    def goal_table(cars):
        return ezr.Tbl([list(goals)] + [goal_row(car) for car in cars])

    reference = goal_table(train) if train else None

    for _ in range(min(budget, len(remaining))):
        labeled = train + inspected
        index = 0
        if labeled:
            table = reference if reference is not None else goal_table(inspected)
            # Reuse guess's feature-space regression with goal distance as its target.
            examples = [
                {**car, "Mpg+": ezr.ydist(table, goal_row(car))}
                for car in labeled
            ]
            predictions = guess(examples, remaining)["mpg"]
            index = min(
                range(len(remaining)),
                key=lambda i: direction * predictions[i],
            )

        car = remaining.pop(index)
        measured = oracle(car["car_id"])
        inspected.append({**car, **{name: measured[name] for name in goals}})

    table = reference if reference is not None else goal_table(inspected)
    selected = min(
        inspected,
        key=lambda car: (
            direction * ezr.ydist(table, goal_row(car)),
            car["car_id"],
        ),
    )
    return {
        "selected_id": selected["car_id"],
        "inspected_ids": [car["car_id"] for car in inspected],
    }
