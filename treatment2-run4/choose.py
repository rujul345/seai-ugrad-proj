from guess import guess


def choose(train, candidates, budget, objective, oracle):
    """Predict overall desirability and test-drive the most promising cars."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    remaining = {car["car_id"]: car for car in candidates}
    if budget <= 0 or not remaining:
        raise ValueError("choosing a car requires at least one test drive")

    goals = ("Lbs-", "Acc+", "Mpg+")
    reference = train
    bounds = []
    if reference:
        for goal in goals:
            low = min(car[goal] for car in reference)
            high = max(car[goal] for car in reference)
            if high > low:
                bounds.append((goal, low, high))

    def score(car):
        total = 0.0
        for goal, low, high in bounds:
            if goal == "Lbs-":
                total += (high - car[goal]) / (high - low)
            else:
                total += (car[goal] - low) / (high - low)
        return total

    # The neighbor model averages its target, so it can predict the combined
    # goal score when that score is supplied in place of MPG.
    examples = [dict(car, **{"Mpg+": score(car)}) for car in train]
    pick = max if objective == "best" else min
    inspected_ids = []
    measured = []

    for _ in range(min(budget, len(remaining))):
        # A single example gives every candidate the same prediction.
        if bounds and len(examples) > 1:
            pool = list(remaining.values())
            predictions = guess(examples, pool)["mpg"]
            _, car_id = pick(zip(predictions, remaining))
        else:
            car_id = pick(remaining)

        car = remaining.pop(car_id)
        outcome = oracle(car_id)
        inspected_ids.append(car_id)
        measured.append(outcome)
        if bounds:
            examples.append(dict(car, **{"Mpg+": score(outcome)}))

    if not bounds:
        # With no varying training goals, use the measured cars for scaling.
        for goal in goals:
            low = min(car[goal] for car in measured)
            high = max(car[goal] for car in measured)
            if high > low:
                bounds.append((goal, low, high))

    _, selected_id = pick(
        (score(car), car_id) for car, car_id in zip(measured, inspected_ids)
    )
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
