from guess import guess
from remember import remember


_GOALS = ("Lbs-", "Acc+", "Mpg+")


def choose(train, candidates, budget, objective, oracle):
    """Use measured goals to select a car within the test-drive budget."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if not candidates or budget <= 0:
        raise ValueError("selection requires a candidate and a positive budget")

    remaining = {car["car_id"]: car for car in candidates}
    inspected = []

    for _ in range(min(budget, len(remaining))):
        examples = [*train, *inspected]
        if examples:
            # Recalculate the goal scales as test drives reveal new extremes.
            scales = []
            for goal in _GOALS:
                low = min(car[goal] for car in examples)
                high = max(car[goal] for car in examples)
                if high > low:
                    ideal = low if goal.endswith("-") else high
                    scales.append((goal, ideal, high - low))

            # The neighbor model averages its target, so give it overall
            # squared goal distance in the field it ordinarily uses for MPG.
            model = [
                {
                    **car,
                    "Mpg+": sum(
                        ((car[goal] - ideal) / span) ** 2
                        for goal, ideal, span in scales
                    ),
                }
                for car in examples
            ]
            candidate_ids = list(remaining)
            predictions = guess(model, list(remaining.values()))["mpg"]
            direction = 1 if objective == "best" else -1
            car_id, _ = min(
                zip(candidate_ids, predictions),
                key=lambda item: (direction * item[1], item[0]),
            )
        else:
            car_id = min(remaining)

        car = remaining.pop(car_id)
        goals = oracle(car_id)
        inspected.append({**car, **{goal: goals[goal] for goal in _GOALS}})

    inspected_ids = [car["car_id"] for car in inspected]
    inspected_set = set(inspected_ids)
    measured = [
        car for car in train if car["car_id"] not in inspected_set
    ] + inspected
    # At most len(train) uninspected cars can precede the best eligible result.
    ranked_ids = remember(measured, k=len(train) + 1)[objective + "_ids"]
    selected_id = next(car_id for car_id in ranked_ids if car_id in inspected_set)
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
