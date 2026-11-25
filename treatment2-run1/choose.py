from guess import guess
from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """Test-drive promising candidates and select one using its measured goals."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget <= 0 or not candidates:
        raise ValueError("at least one candidate and one test drive are required")

    ranking_key = "best_ids" if objective == "best" else "worst_ids"
    remaining = {car["car_id"]: car for car in candidates}
    known = list(train)
    inspected = {}

    for _ in range(min(budget, len(remaining))):
        if len(remaining) == 1 or not known:
            car_id = min(remaining)
        else:
            estimates = [dict(car) for car in remaining.values()]
            # Use the same feature-weighted neighbors for all three goals.
            for goal in ("Lbs-", "Acc+", "Mpg+"):
                examples = known
                if goal != "Mpg+":
                    examples = [dict(car, **{"Mpg+": car[goal]}) for car in known]
                predictions = guess(examples, estimates)["mpg"]
                for car, prediction in zip(estimates, predictions):
                    car[goal] = prediction

            ranked = remember(known + estimates, k=len(known) + len(estimates))
            car_id = next(car_id for car_id in ranked[ranking_key]
                          if car_id in remaining)

        measured = dict(remaining.pop(car_id), **oracle(car_id))
        inspected[car_id] = measured
        known.append(measured)

    ranked = remember(known, k=len(known))
    selected_id = next(car_id for car_id in ranked[ranking_key]
                       if car_id in inspected)
    return {"selected_id": selected_id, "inspected_ids": list(inspected)}
