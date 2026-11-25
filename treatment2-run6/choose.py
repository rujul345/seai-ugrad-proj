from guess import guess
from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """Use predicted goal scores to prioritize test drives."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    remaining = {car["car_id"]: car for car in candidates}
    drive_count = min(budget, len(remaining))
    if drive_count <= 0:
        raise ValueError("choosing a car requires at least one test drive")

    goals = ("Lbs-", "Acc+", "Mpg+")
    columns = ("Clndrs", "Volume", "Model")
    direction = 1 if objective == "best" else -1
    bounds = {}
    if train:
        for column in goals:
            values = [car[column] for car in train]
            bounds[column] = (min(values), max(values))

    def goal_distance(car):
        distance = 0.0
        for column, (low, high) in bounds.items():
            if high > low:
                ideal = low if column == "Lbs-" else high
                distance += ((car[column] - ideal) / (high - low)) ** 2
        return distance

    predictions = {}
    if train and drive_count < len(remaining):
        # Reuse the regression forest with overall goal distance as its target.
        training_rows = [dict(car, **{"Mpg+": goal_distance(car)}) for car in train]
        estimates = guess(training_rows, list(remaining.values()))["mpg"]
        predictions = dict(zip(remaining, estimates))

    inspected_ids = []
    observations = []
    adjustments = dict.fromkeys(remaining, 0.0)
    weights = dict.fromkeys(remaining, 2.0)
    scales = (2, 60, 5)

    for _ in range(drive_count):
        if predictions:
            car_id = min(
                remaining,
                key=lambda key: (
                    direction * (
                        predictions[key] + adjustments[key] / weights[key]
                    ),
                    key,
                ),
            )
        else:
            car_id = min(remaining)

        car = remaining.pop(car_id)
        observed = oracle(car_id)
        observations.append({column: observed[column] for column in goals})
        inspected_ids.append(car_id)

        if predictions and len(inspected_ids) < drive_count:
            # Correct predictions locally using the latest observed error.
            residual = goal_distance(observed) - predictions[car_id]
            for key, other in remaining.items():
                separation = sum(
                    ((car[column] - other[column]) / scale) ** 2
                    for column, scale in zip(columns, scales)
                )
                if car["origin"] != other["origin"]:
                    separation += 1
                weight = 1 / (1 + separation) ** 2
                adjustments[key] += weight * residual
                weights[key] += weight

    # Use local IDs to break ties by actual car ID and to distinguish the
    # test-driven cars from the rows that carry the training goal ranges.
    ordered = sorted(zip(inspected_ids, observations))
    ranking_rows = [
        dict(observed, car_id=index)
        for index, (_, observed) in enumerate(ordered)
    ]
    if bounds:
        for endpoint in (0, 1):
            anchor = {column: bounds[column][endpoint] for column in goals}
            ranking_rows.append(dict(anchor, car_id=len(ranking_rows)))

    ranking = remember(ranking_rows, k=len(ranking_rows))
    selected = next(
        index for index in ranking[objective + "_ids"] if index < len(ordered)
    )
    return {"selected_id": ordered[selected][0], "inspected_ids": inspected_ids}
