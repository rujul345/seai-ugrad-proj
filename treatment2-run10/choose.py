from guess import guess
from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """Select the best or worst candidate among at most budget test drives."""
    remaining = {car["car_id"]: car for car in candidates}
    if budget <= 0 or not remaining:
        raise ValueError("Choosing a car requires at least one candidate and test drive.")

    goals = ("Lbs-", "Acc+", "Mpg+")
    known = list(train)
    inspected_ids = []
    worst = objective == "worst"

    for _ in range(min(budget, len(remaining))):
        pool = list(remaining.values())
        if known:
            distances = [0.0] * len(pool)
            for goal in goals:
                low = min(car[goal] for car in known)
                high = max(car[goal] for car in known)
                if low == high:
                    continue

                # Reuse the feature-neighbor model with each goal as its target.
                examples = [dict(car, **{"Mpg+": car[goal]}) for car in known]
                estimates = guess(examples, pool)["mpg"]
                for index, estimate in enumerate(estimates):
                    gap = estimate - low if goal.endswith("-") else high - estimate
                    distances[index] += (gap / (high - low)) ** 2

            index = min(
                range(len(pool)),
                key=lambda index: (
                    -distances[index] if worst else distances[index],
                    -pool[index]["car_id"] if worst else pool[index]["car_id"],
                ),
            )
            car = pool[index]
        else:
            # Engine size gives an initial ordering before any goals are known.
            car = min(
                pool,
                key=lambda car: (
                    car["Volume"] is None,
                    (-1 if worst else 1) * (car["Volume"] or 0),
                    -car["car_id"] if worst else car["car_id"],
                ),
            )

        car_id = car["car_id"]
        measured = oracle(car_id)
        inspected_ids.append(car_id)
        known.append({**car, **{goal: measured[goal] for goal in goals}})
        del remaining[car_id]

    ranking = remember(known, k=len(known))
    inspected = set(inspected_ids)
    ranked_ids = ranking["worst_ids" if worst else "best_ids"]
    selected_id = next(car_id for car_id in ranked_ids if car_id in inspected)
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
