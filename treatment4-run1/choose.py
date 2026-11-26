from guess import guess

_GOALS = ("Lbs-", "Acc+", "Mpg+")
_FEATURES = ("Clndrs", "Volume", "Model", "origin")


def _bounds(cars):
    return {
        goal: (min(car[goal] for car in cars), max(car[goal] for car in cars))
        for goal in _GOALS
    }


def _squared_gap(value, goal, bounds):
    low, high = bounds[goal]
    if low == high:
        return 0.0
    gap = value - low if goal.endswith("-") else high - value
    return (gap / (high - low)) ** 2


def _predicted_distances(train, candidates, bounds):
    scores = [0.0] * len(candidates)
    for goal in _GOALS:
        low, high = bounds[goal]
        if low == high:
            continue

        # Reuse the feature regressor to predict each goal's contribution
        # to squared distance from the ideal.
        target_rows = [
            {
                **{name: car[name] for name in _FEATURES},
                "Mpg+": _squared_gap(car[goal], goal, bounds),
            }
            for car in train
        ]
        contributions = guess(target_rows, candidates)["mpg"]
        scores = [
            score + max(0.0, contribution)
            for score, contribution in zip(scores, contributions)
        ]
    return scores


def choose(train, candidates, budget, objective, oracle):
    """Test-drive promising candidates and select by their observed goals."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget <= 0 or not candidates:
        raise ValueError("selection requires a candidate and at least one test drive")

    direction = 1 if objective == "best" else -1
    if train:
        bounds = _bounds(train)
        scores = _predicted_distances(train, candidates, bounds)
        ranked = sorted(
            zip(scores, candidates),
            key=lambda item: (direction * item[0], item[1]["car_id"]),
        )
        ordered_ids = [car["car_id"] for _, car in ranked]
    else:
        ordered_ids = sorted(car["car_id"] for car in candidates)

    inspected_ids = ordered_ids[:budget]
    observed = {car_id: oracle(car_id) for car_id in inspected_ids}
    if not train:
        bounds = _bounds(list(observed.values()))

    selected_id = min(
        inspected_ids,
        key=lambda car_id: (
            direction * sum(
                _squared_gap(observed[car_id][goal], goal, bounds)
                for goal in _GOALS
            ),
            car_id,
        ),
    )
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
