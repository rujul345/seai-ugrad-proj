import ezr
from guess import guess


def choose(train, candidates, budget, objective, oracle):
    """Use predicted overall performance to prioritize test drives."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget <= 0 or not candidates:
        raise ValueError("choosing a car requires at least one test drive")

    goals = ["Lbs-", "Acc+", "Mpg+"]
    direction = 1 if objective == "best" else -1
    remaining = {car["car_id"]: car for car in candidates}
    inspected_ids = []
    measured = []
    examples = []

    def goal_row(car):
        return [car[goal] for goal in goals]

    def score(row):
        return direction * ezr.ydist(table, row)

    def add_example(car, row):
        # The neighbor predictor uses Mpg+ as its regression target.
        examples.append({**car, "Mpg+": score(row)})

    if train:
        table = ezr.Tbl([goals, *(goal_row(car) for car in train)])
        for car, row in zip(train, table.rows):
            add_example(car, row)

    for _ in range(min(budget, len(remaining))):
        if examples:
            predictions = guess(examples, list(remaining.values()))["mpg"]
            car_id = min(zip(predictions, remaining))[1]
        else:
            car_id = next(iter(remaining))

        car = remaining.pop(car_id)
        row = goal_row(oracle(car_id))
        inspected_ids.append(car_id)
        measured.append(row)
        if train:
            add_example(car, row)

    if not train:
        table = ezr.Tbl([goals, *measured])

    selected = min(
        range(len(inspected_ids)),
        key=lambda index: score(measured[index]),
    )
    return {
        "selected_id": inspected_ids[selected],
        "inspected_ids": inspected_ids,
    }
