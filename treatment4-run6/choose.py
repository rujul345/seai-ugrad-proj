from math import fsum

from guess import guess
from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """Select an inspected car using distance from the ideal across all goals."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("choose requires a candidate and at least one test drive")

    worst = objective == "worst"
    direction = -1 if worst else 1
    goals = []
    if train:
        for column in ("Lbs-", "Acc+", "Mpg+"):
            low = min(car[column] for car in train)
            high = max(car[column] for car in train)
            if high > low:
                ideal = low if column.endswith("-") else high
                goals.append((column, ideal, high - low))

    def distance(car):
        return fsum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in goals
        )

    def rank(score, car_id):
        return direction * score, direction * car_id

    if train:
        # Reuse guess's feature encoding and regressor, with overall distance
        # as the target in the copies passed to the model.
        if goals and budget < len(candidates):
            training_scores = [dict(car, **{"Mpg+": distance(car)}) for car in train]
            predictions = guess(training_scores, candidates)["mpg"]
        else:
            predictions = [0.0] * len(candidates)
    else:
        # Engine size is a proxy for weight and fuel economy until goals are known.
        predictions = [car["Volume"] for car in candidates]

    ranked = sorted(
        zip(predictions, candidates),
        key=lambda item: rank(item[0], item[1]["car_id"]),
    )

    inspected_ids = []
    measured_cars = []
    selected_id = None
    selected_rank = None
    for _, car in ranked[:budget]:
        car_id = car["car_id"]
        measured = oracle(car_id)
        inspected_ids.append(car_id)

        if not train:
            measured_cars.append(dict(measured, car_id=car_id))
            continue

        score = distance(measured)
        measured_rank = rank(score, car_id)
        if selected_rank is None or measured_rank < selected_rank:
            selected_id = car_id
            selected_rank = measured_rank

        # Zero is the lower bound, and omitting every goal makes all cars tie.
        if not goals or (not worst and score == 0.0):
            break

    if not train:
        result_key = "worst_ids" if worst else "best_ids"
        selected_id = remember(measured_cars, k=1)[result_key][0]

    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
