from math import isfinite, sqrt

import ezr


def spot(train, test):
    """Score unusual measurements and fuel-efficiency claims against known cars."""
    names = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
    minimum_spreads = (0.75, 15.0, 1.0, 0.0, 180.0, 1.2, 3.0)
    numeric = (0, 1, 2, 4, 5, 6)

    if not test:
        return {"scores": [], "flags": []}

    def measurements(car):
        return tuple(car.get(name) for name in names)

    def valid(row):
        return (
            all(
                isinstance(row[index], (int, float))
                and isfinite(row[index])
                and row[index] > 0
                for index in numeric
            )
            and row[0] in (3, 4, 5, 6, 8)
            and row[2] == int(row[2])
            and 70 <= row[2] <= 82
            and row[3] in (1, 2, 3)
        )

    reference = [(car["car_id"], measurements(car)) for car in train]
    table = ezr.Tbl([names] + [row for _, row in reference])
    spreads = {
        index: max(minimum_spreads[index], 0.15 * ezr.div(table.cols[index]))
        for index in numeric
    }
    bounds = {
        index: (
            min(row[index] for row in table.rows),
            max(row[index] for row in table.rows),
        )
        for index in numeric
    } if reference else {}

    # For each measurement, compare cars using the other measurements only.
    # MPG comparisons give extra weight to displacement, model year and weight.
    mpg_weights = (0.7, 2.0, 1.3, 0.12, 2.0, 0.35, 0.0)
    other_weights = (0.8, 1.0, 0.6, 0.12, 1.0, 0.65, 0.7)
    weights_by_target = {
        index: mpg_weights if index == 6 else other_weights
        for index in numeric
    }

    def score(car_id, row):
        if not valid(row):
            return 100.0

        neighbors = []
        for example_id, example in reference:
            if car_id == example_id:
                continue
            gaps = tuple(
                ezr.gap(table.cols[index], value, example[index]) ** 2
                for index, value in enumerate(row)
            )
            neighbors.append((gaps, example))

        if not neighbors:
            return 0.0

        worst = 0.0
        for target in numeric:
            weights = weights_by_target[target]
            ranked = sorted(
                (
                    (
                        sum(
                            weight * gap
                            for index, (weight, gap) in enumerate(zip(weights, gaps))
                            if index != target
                        ),
                        example[target],
                    )
                    for gaps, example in neighbors
                ),
                key=lambda pair: pair[0],
            )
            cutoff = ranked[min(9, len(ranked) - 1)][0]
            nearby = [
                (1.0 / (0.025 + distance), value)
                for distance, value in ranked
                if distance <= cutoff
            ]
            total = sum(weight for weight, _ in nearby)
            expected = sum(weight * value for weight, value in nearby) / total
            variance = sum(
                weight * (value - expected) ** 2 for weight, value in nearby
            ) / total

            scale = max(spreads[target], sqrt(variance))
            error = row[target] - expected
            residual = abs(error) / scale
            if target == 6 and error > 0:
                residual *= 1.15

            low, high = bounds[target]
            outside = max(low - row[target], row[target] - high, 0.0)
            worst = max(worst, residual, outside / spreads[target])

        return float(worst)

    # Use leave-one-out training scores to account for naturally unusual cars.
    threshold = 3.5
    if len(reference) >= 20:
        baseline = sorted(score(car_id, row) for car_id, row in reference if valid(row))
        if baseline:
            threshold = max(threshold, baseline[int(0.97 * (len(baseline) - 1))])

    scores = [score(car["car_id"], measurements(car)) for car in test]
    return {"scores": scores, "flags": [value > threshold for value in scores]}
