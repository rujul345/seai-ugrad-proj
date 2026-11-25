from math import isfinite


def spot(train, test):
    """Score unusual measurements and MPG claims against comparable cars."""
    if not test:
        return {"scores": [], "flags": []}

    # The scales describe meaningful differences between comparable cars.
    # The residual floors keep small or unusually uniform samples from
    # making ordinary measurement differences look suspicious.
    numeric = ("Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    scales = (65.0, 4.0, 600.0, 3.0, 7.0)
    floors = (25.0, 3.0, 240.0, 2.5, 5.0)
    names = numeric + ("Clndrs", "origin")

    def measurements(car):
        return tuple(car[name] for name in names)

    def valid_value(index, value):
        if value is None or not isfinite(value):
            return False
        if index == 1:
            return 70 <= value <= 82 and value == int(value)
        if index == 5:
            return value in (3, 4, 5, 6, 8)
        if index == 6:
            return value in (1, 2, 3)
        return value > 0

    references = [(car["car_id"], measurements(car)) for car in train]
    references = [
        (car_id, row)
        for car_id, row in references
        if all(valid_value(i, value) for i, value in enumerate(row))
    ]

    def residual(row, omitted, target):
        neighbors = []
        for car_id, reference in references:
            if car_id == omitted:
                continue

            distance = sum(
                min(8.0, abs(row[i] - reference[i]) / scale) ** 2
                for i, scale in enumerate(scales)
                if i != target and valid_value(i, row[i])
            )
            if valid_value(5, row[5]):
                distance += ((row[5] - reference[5]) / 2.0) ** 2
            if valid_value(6, row[6]):
                distance += 0.4 * (row[6] != reference[6])
            neighbors.append((distance, reference[target]))

        if not neighbors:
            return 0.0

        neighbors.sort()
        weighted_total = 0.0
        total_weight = 0.0
        for distance, value in neighbors[:12]:
            weight = 1.0 / (0.2 + distance)
            weighted_total += weight * value
            total_weight += weight
        return row[target] - weighted_total / total_weight

    def tail_limit(errors, floor):
        if not errors:
            return floor
        errors.sort()
        return max(floor, 1.05 * errors[int(0.98 * (len(errors) - 1))])

    limits = []
    ranges = []
    if references:
        for i, floor in enumerate(floors):
            values = [row[i] for _, row in references]
            ranges.append((min(values), max(values)))
            if len(references) >= 8:
                errors = [
                    residual(row, car_id, i) for car_id, row in references
                ]
                limits.append((
                    tail_limit([-error for error in errors], floor),
                    tail_limit(errors, floor),
                ))
            else:
                limits.append((floor, floor))

    scores = []
    flags = []
    for car in test:
        row = measurements(car)
        score = 0.0
        for i, value in enumerate(row):
            if not valid_value(i, value):
                score = max(score, 3.0)
                continue
            if i >= len(numeric) or not references:
                continue

            low, high = ranges[i]
            below, above = limits[i]
            # Check both the observed range and the value predicted from
            # the other measurements. The candidate value never selects
            # its own neighbors.
            score = max(
                score,
                (low - value) / (0.5 * below),
                (value - high) / (0.5 * above),
            )
            if len(references) >= 8:
                error = residual(row, car["car_id"], i)
                score = max(score, -error / below, error / above)

        scores.append(float(score))
        flags.append(score > 1.0)

    return {"scores": scores, "flags": flags}
