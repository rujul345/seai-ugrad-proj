from guess import guess as _guess
from remember import remember as _remember


def choose(train, candidates, budget, objective, oracle):
    """Use feature-based predictions to prioritize test drives."""
    if budget < 1 or not candidates:
        raise ValueError("Selecting a car requires a candidate and a test drive.")

    goals = ("Lbs-", "Acc+", "Mpg+")
    known = list(train)
    remaining = list(candidates)
    inspected_ids = []
    worst = objective == "worst"

    for _ in range(min(budget, len(remaining))):
        index = 0
        if known and len(remaining) > 1:
            scales = []
            for goal in goals:
                low = min(car[goal] for car in known)
                high = max(car[goal] for car in known)
                if high > low:
                    ideal = low if goal == "Lbs-" else high
                    scales.append((goal, ideal, high - low))

            if scales:
                # Use the existing feature-based regressor to predict the
                # squared distance from the ideal across all three goals.
                scored = [
                    dict(car, **{
                        "Mpg+": sum(
                            ((car[goal] - ideal) / span) ** 2
                            for goal, ideal, span in scales
                        )
                    })
                    for car in known
                ]
                estimates = _guess(scored, remaining)["mpg"]
                select = max if worst else min
                index = select(range(len(remaining)), key=estimates.__getitem__)

        car = remaining.pop(index)
        car_id = car["car_id"]
        measured = oracle(car_id)
        inspected_ids.append(car_id)
        known.append({**car, **{goal: measured[goal] for goal in goals}})

    if len(inspected_ids) == 1:
        selected_id = inspected_ids[0]
    else:
        # Rank with the original goal values and include training cars when
        # establishing the goal ranges.
        ranking = _remember(known, k=len(known))
        inspected = set(inspected_ids)
        order = ranking["worst_ids" if worst else "best_ids"]
        selected_id = next(car_id for car_id in order if car_id in inspected)

    return {"selected_id": selected_id, "inspected_ids": inspected_ids}