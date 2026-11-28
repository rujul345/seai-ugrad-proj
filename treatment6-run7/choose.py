import ezr
from guess import guess


def choose(train, candidates, budget, objective, oracle):
    """Use predicted goal values to prioritize test drives."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("selection requires at least one candidate and test drive")

    features = ("Clndrs", "Volume", "Model", "origin")
    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1

    def feature_row(car):
        return [car[name] if car.get(name) is not None else "?" for name in features]

    def goal_row(car):
        return [car[name] for name in goals]

    remaining = {car["car_id"]: car for car in candidates}
    reference = list(train)
    measured = []
    goal_table = ezr.Tbl([list(goals), *(goal_row(car) for car in train)])

    # Keep the goal scale fixed when historical data is available.
    for _ in range(min(budget, len(remaining))):
        if not reference:
            selected_id = next(iter(remaining))
        else:
            feature_table = ezr.Tbl(
                [list(features), *(feature_row(car) for car in reference)]
            )
            pending = list(remaining.values())
            mpg_predictions = guess(reference, pending)["mpg"]
            priorities = []

            for car, mpg in zip(pending, mpg_predictions):
                query = feature_row(car)
                neighbors = []
                for row, known in zip(feature_table.rows, reference):
                    distance = sum(
                        weight * ezr.gap(col, query[col.at], row[col.at]) ** 2
                        for col, weight in zip(
                            feature_table.x, (0.35, 1.0, 0.5, 0.12)
                        )
                        if query[col.at] != "?"
                    )
                    neighbors.append((distance, known))

                neighbors.sort(key=lambda item: item[0])
                cutoff = neighbors[min(8, len(neighbors)) - 1][0]
                smoothing = max(0.001, 0.15 * cutoff)
                total_weight = weight_sum = acceleration_sum = 0.0
                for distance, known in neighbors:
                    if distance > cutoff:
                        break
                    weight = 1.0 / (distance + smoothing)
                    total_weight += weight
                    weight_sum += weight * known["Lbs-"]
                    acceleration_sum += weight * known["Acc+"]

                prediction = [
                    weight_sum / total_weight,
                    acceleration_sum / total_weight,
                    mpg,
                ]
                priorities.append(
                    (direction * ezr.ydist(goal_table, prediction), car["car_id"])
                )

            _, selected_id = min(priorities)

        car = remaining.pop(selected_id)
        observed = oracle(selected_id)
        labeled = {**car, **{name: observed[name] for name in goals}}
        measured.append(labeled)
        reference.append(labeled)
        if not train:
            ezr.addRow(goal_table, goal_row(labeled))

    winner = min(
        measured,
        key=lambda car: direction * ezr.ydist(goal_table, goal_row(car)),
    )
    return {
        "selected_id": winner["car_id"],
        "inspected_ids": [car["car_id"] for car in measured],
    }
