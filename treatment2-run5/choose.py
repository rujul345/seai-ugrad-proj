from guess import guess
from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """Test-drive promising candidates and return the best or worst observed."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("at least one candidate and one test drive are required")

    goals = ("Lbs-", "Acc+", "Mpg+")
    remaining = {car["car_id"]: car for car in candidates}
    inspected_ids = []
    inspected = []
    best = objective == "best"

    for _ in range(min(budget, len(remaining))):
        known = [*train, *inspected]
        pool = list(remaining.values())
        if known:
            bounds = [
                (min(car[goal] for car in known), max(car[goal] for car in known))
                for goal in goals
            ]
            examples = []
            for car in known:
                distance = 0.0
                for goal, (low, high) in zip(goals, bounds):
                    if high == low:
                        continue
                    gap = car[goal] - low if goal.endswith("-") else high - car[goal]
                    distance += (gap / (high - low)) ** 2
                # Reuse the MPG regressor to predict overall distance from ideal.
                examples.append({**car, "Mpg+": distance})
            predictions = guess(examples, pool)["mpg"]
        else:
            predictions = [0.0] * len(pool)

        # Engine size breaks ties when the goal estimates carry no distinction.
        pick = min if best else max
        _, candidate = pick(
            zip(predictions, pool),
            key=lambda pair: (pair[0], pair[1]["Volume"]),
        )
        car_id = candidate["car_id"]
        measured = oracle(car_id)
        inspected.append({**candidate, **{goal: measured[goal] for goal in goals}})
        inspected_ids.append(car_id)
        del remaining[car_id]

    known = [*train, *inspected]
    ranking = remember(known, k=len(known))[f"{objective}_ids"]
    driven = set(inspected_ids)
    selected_id = next(car_id for car_id in ranking if car_id in driven)
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
