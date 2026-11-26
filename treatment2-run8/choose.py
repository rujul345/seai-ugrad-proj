from guess import guess
from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """Use measured goals to select the best or worst inspected candidate."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget <= 0 or not candidates:
        raise ValueError("choose requires at least one available test drive")

    goals = ("Lbs-", "Acc+", "Mpg+")
    features = ("Clndrs", "Volume", "Model", "origin")
    remaining = {car["car_id"]: car for car in candidates}
    reference = {car["car_id"]: car for car in train}
    inspected_ids = []
    inspected_profiles = set()

    def profile(car):
        return tuple(car[name] for name in features)

    for _ in range(min(budget, len(remaining))):
        queries = list(remaining.values())
        if reference:
            bounds = []
            for goal in goals:
                values = [car[goal] for car in reference.values()]
                low, high = min(values), max(values)
                if low != high:
                    ideal = low if goal.endswith("-") else high
                    bounds.append((goal, ideal, high - low))

            # Use guess's feature distances to predict overall goal distance.
            # Its target column can hold any numeric response.
            scored_rows = [
                {
                    **car,
                    "Mpg+": sum(
                        ((car[goal] - ideal) / span) ** 2
                        for goal, ideal, span in bounds
                    ),
                }
                for car in reference.values()
            ]
            predictions = guess(scored_rows, queries)["mpg"]
        else:
            predictions = [0.0] * len(queries)

        direction = 1 if objective == "best" else -1
        car, _ = min(
            zip(queries, predictions),
            key=lambda pair: (
                direction * pair[1],
                profile(pair[0]) in inspected_profiles,
                pair[0]["car_id"],
            ),
        )
        car_id = car["car_id"]
        measured = oracle(car_id)
        reference[car_id] = {**car, **{goal: measured[goal] for goal in goals}}
        inspected_ids.append(car_id)
        inspected_profiles.add(profile(car))
        del remaining[car_id]

    # Normalize against all known cars, then select from measured candidates.
    ranking = remember(list(reference.values()), k=len(reference))
    inspected = set(inspected_ids)
    selected_id = next(
        car_id for car_id in ranking[objective + "_ids"] if car_id in inspected
    )
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
