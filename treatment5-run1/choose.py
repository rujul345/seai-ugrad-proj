from heapq import nsmallest

import ezr


def choose(train, candidates, budget, objective, oracle):
    """Use measured goal distance to select the best or worst inspected car."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("at least one candidate and one test drive are required")

    features = ("Volume", "Model", "Clndrs")
    goals = ("Lbs-", "Acc+", "Mpg+")
    cars = sorted(train, key=lambda car: car["car_id"])
    goal_table = ezr.Tbl([list(goals)] + [
        [car[name] for name in goals] for car in cars
    ])
    direction = 1 if objective == "best" else -1

    columns = [
        ezr.adds(
            (car[name] for car in (*cars, *candidates) if car[name] is not None),
            ezr.Num(name),
        )
        for name in features
    ]

    def inputs(car):
        return tuple(
            None if car[col.txt] is None else ezr.norm(col, car[col.txt])
            for col in columns
        ) + (car["origin"],)

    def distance(left, right):
        numeric = sum(
            weight * (0.25 if a is None or b is None else (a - b) ** 2)
            for a, b, weight in zip(left[:3], right[:3], (2.0, 1.0, 0.5))
        )
        return numeric + 0.04 * (left[3] != right[3])

    def score(values):
        return direction * ezr.ydist(goal_table, values)

    examples = [
        (inputs(car), score(values))
        for car, values in zip(cars, goal_table.rows)
    ]
    remaining = {car["car_id"]: inputs(car) for car in candidates}
    inspected = {}

    def priority(car_id):
        if not examples:
            return car_id

        point = remaining[car_id]
        neighbors = nsmallest(
            12, ((distance(point, other), value) for other, value in examples)
        )
        weighted_score = total_weight = 0.0
        for gap, value in neighbors:
            weight = 1.0 / (0.005 + gap)
            weighted_score += weight * value
            total_weight += weight
        return weighted_score / total_weight, car_id

    for _ in range(min(budget, len(remaining))):
        car_id = min(remaining, key=priority)
        point = remaining.pop(car_id)
        measured = oracle(car_id)
        values = [measured[name] for name in goals]
        inspected[car_id] = values
        if cars:
            examples.append((point, score(values)))

    if not cars:
        goal_table = ezr.Tbl([list(goals), *inspected.values()])

    selected = min(inspected, key=lambda car_id: (score(inspected[car_id]), car_id))
    return {"selected_id": selected, "inspected_ids": list(inspected)}
