from math import log, sqrt


def choose(train, candidates, budget, objective, oracle):
    """Select an inspected car by its measured distance from the ideal."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("selection requires a candidate and a positive budget")

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    scales = []
    if train:
        for column, maximize in goals:
            low = min(car[column] for car in train)
            high = max(car[column] for car in train)
            if high > low:
                scales.append((column, high if maximize else low, high - low))
    else:
        scales = [("Lbs-", 1600, 3600), ("Acc+", 25, 17), ("Mpg+", 50, 42)]

    def score(car):
        return sum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in scales
        )

    def features(car):
        return (
            log(max(1.0, car["Volume"]) / 150.0),
            car["Clndrs"],
            car["Model"],
            car["origin"],
        )

    def distance_squared(first, second):
        volume, cylinders, year, origin = first
        other_volume, other_cylinders, other_year, other_origin = second
        return (
            ((volume - other_volume) / 0.25) ** 2
            + ((cylinders - other_cylinders) / 2.0) ** 2
            + ((year - other_year) / 4.0) ** 2
            + 0.5 * (origin != other_origin)
        )

    direction = 1 if objective == "best" else -1
    observed = [(features(car), score(car)) for car in train]
    remaining = {car["car_id"]: features(car) for car in candidates}

    def priority(row):
        if not observed:
            volume, cylinders, year, _ = row
            return direction * (volume + 0.15 * (cylinders - 4) - 0.06 * (year - 76))

        neighbors = sorted(
            (distance_squared(row, reference), measured)
            for reference, measured in observed
        )[:12]
        weights = [1.0 / (0.15 + distance) for distance, _ in neighbors]
        total_weight = sum(weights)
        mean = sum(
            weight * measured for weight, (_, measured) in zip(weights, neighbors)
        ) / total_weight
        variance = sum(
            weight * (measured - mean) ** 2
            for weight, (_, measured) in zip(weights, neighbors)
        ) / total_weight

        # Give candidates with promising but uncertain outcomes a chance.
        return direction * mean - 0.35 * sqrt(variance)

    inspected_ids = []
    selected = None
    for _ in range(min(budget, len(remaining))):
        car_id = min(remaining, key=lambda car_id: (priority(remaining[car_id]), car_id))
        row = remaining.pop(car_id)
        measured = score(oracle(car_id))
        inspected_ids.append(car_id)
        observed.append((row, measured))

        result = (direction * measured, car_id)
        if selected is None or result < selected:
            selected = result

        # Squared distance cannot improve on zero.
        if objective == "best" and measured == 0:
            break
        if not scales:
            break

    return {"selected_id": selected[1], "inspected_ids": inspected_ids}
