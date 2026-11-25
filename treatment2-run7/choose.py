from guess import guess
from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """Test-drive promising candidates and return the best or worst measured car."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget <= 0 or not candidates:
        raise ValueError("selection requires a candidate and a positive budget")

    goals = ("Lbs-", "Acc+", "Mpg+")
    rank_key = f"{objective}_ids"
    remaining = {car["car_id"]: car for car in candidates}
    known = list(train)
    inspected_ids = []

    for _ in range(min(budget, len(remaining))):
        if known and len(remaining) > 1:
            pool = list(remaining.values())
            predicted = [{"car_id": car["car_id"]} for car in pool]

            # Use the same feature-based predictor for each of the three goals.
            for goal in goals:
                references = (
                    known if goal == "Mpg+"
                    else [dict(car, **{"Mpg+": car[goal]}) for car in known]
                )
                values = guess(references, pool)["mpg"]
                for car, value in zip(predicted, values):
                    car[goal] = value

            # Include known cars so predicted goals use the observed ranges.
            ranking = remember(known + predicted, len(known) + len(predicted))
            car_id = next(car_id for car_id in ranking[rank_key] if car_id in remaining)
        else:
            car_id = min(remaining)

        measured = oracle(car_id)
        car = remaining.pop(car_id)
        known.append(dict(car, **{goal: measured[goal] for goal in goals}))
        inspected_ids.append(car_id)

    inspected = set(inspected_ids)
    ranking = remember(known, len(known))
    return {
        "selected_id": next(car_id for car_id in ranking[rank_key] if car_id in inspected),
        "inspected_ids": inspected_ids,
    }
