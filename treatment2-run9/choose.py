from guess import guess


def choose(train, candidates, budget, objective, oracle):
    """Inspect likely extremes and select a car using its measured goals."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("selection requires a candidate and a positive budget")

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    direction = 1 if objective == "best" else -1

    def goal_scales(cars):
        scales = []
        for name, maximize in goals:
            values = [car[name] for car in cars]
            if values:
                low, high = min(values), max(values)
                if high > low:
                    scales.append((name, high if maximize else low, high - low))
        return scales

    def rank_key(car, scales):
        distance = sum(
            ((car[name] - ideal) / span) ** 2
            for name, ideal, span in scales
        )
        return direction * distance, car["car_id"]

    predicted = [{"car_id": car["car_id"]} for car in candidates]
    if train:
        for name, _ in goals:
            # Reuse guess's feature distances and neighbor weighting for each goal.
            reference = (
                train if name == "Mpg+"
                else [dict(car, **{"Mpg+": car[name]}) for car in train]
            )
            estimates = guess(reference, candidates)["mpg"]
            for car, estimate in zip(predicted, estimates):
                car[name] = estimate

    scales = goal_scales(train)
    predicted.sort(key=lambda car: rank_key(car, scales))

    measured = []
    for car in predicted[:budget]:
        car_id = car["car_id"]
        measured.append(dict(oracle(car_id), car_id=car_id))

    # Include measured extremes so every observed goal lies within its scale.
    scales = goal_scales([*train, *measured])
    selected = min(measured, key=lambda car: rank_key(car, scales))
    return {
        "selected_id": selected["car_id"],
        "inspected_ids": [car["car_id"] for car in measured],
    }
