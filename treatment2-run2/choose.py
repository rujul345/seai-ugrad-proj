from guess import guess
from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """Test-drive promising candidates and return the measured extreme."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("choosing a car requires a candidate and a test drive")

    goals = ("Lbs-", "Acc+", "Mpg+")
    choose_best = objective == "best"
    pick = min if choose_best else max
    remaining = {car["car_id"]: car for car in candidates}
    inspected = []

    for _ in range(min(budget, len(remaining))):
        known = [*train, *inspected]
        pool = list(remaining.values())
        if known and len(pool) > 1:
            bounds = [
                (min(row[goal] for row in known),
                 max(row[goal] for row in known))
                for goal in goals
            ]

            # Fit the expected squared distance to the ideal directly.
            # This accounts for the spread in goal values among similar cars.
            examples = []
            for row in known:
                loss = 0.0
                for goal, (low, high) in zip(goals, bounds):
                    if high != low:
                        gap = row[goal] - low if goal == "Lbs-" else high - row[goal]
                        loss += (gap / (high - low)) ** 2
                examples.append({**row, "Mpg+": loss})

            losses = guess(examples, pool)["mpg"]
            index = pick(range(len(pool)), key=losses.__getitem__)
            candidate = pool[index]
        elif len(pool) == 1:
            candidate = pool[0]
        else:
            # With no measured goals, use engine size and model year.
            candidate = pick(pool, key=lambda car: (car["Volume"], -car["Model"]))

        car_id = candidate["car_id"]
        measured = oracle(car_id)
        inspected.append({**candidate, **{goal: measured[goal] for goal in goals}})
        del remaining[car_id]

    inspected_ids = [car["car_id"] for car in inspected]
    inspected_set = set(inspected_ids)
    reference = [car for car in train if car["car_id"] not in inspected_set]
    comparison = reference + inspected
    ranking = remember(comparison, k=len(comparison))
    order = ranking["best_ids" if choose_best else "worst_ids"]
    selected_id = next(car_id for car_id in order if car_id in inspected_set)
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
