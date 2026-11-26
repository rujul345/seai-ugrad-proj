from math import isfinite, sqrt
from statistics import median

from guess import guess


def spot(train, test):
    """Return one anomaly score and flag per test car."""
    measurements = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    goals = ("Lbs-", "Acc+", "Mpg+")

    def invalid(car):
        return car["origin"] not in (1, 2, 3) or any(
            car[column] is None or not isfinite(car[column])
            for column in measurements
        )

    bounds = {}
    for column in measurements:
        values = [car[column] for car in train]
        if values:
            low, high = min(values), max(values)
            bounds[column] = (low, high, high - low or 1.0)

    # Use the existing MPG predictor for each measured goal.
    models = {
        goal: train if goal == "Mpg+" else [
            dict(car, **{"Mpg+": car[goal]}) for car in train
        ]
        for goal in goals
    }

    def signals(car):
        references = [
            known for known in train if known["car_id"] != car["car_id"]
        ]
        if not references:
            return None

        nearest = sqrt(min(
            sum(
                ((car[column] - known[column]) / bounds[column][2]) ** 2
                for column in measurements
            ) + 0.04 * (car["origin"] != known["origin"])
            for known in references
        ))

        residuals = []
        for goal in goals:
            model = [
                known for known in models[goal]
                if known["car_id"] != car["car_id"]
            ]
            predicted = guess(model, [car])["mpg"][0]
            residuals.append(abs(car[goal] - predicted) / bounds[goal][2])

        return [nearest, *residuals]

    # Leave each reference car out of its own prediction and neighbor search.
    calibration = [row for car in train if (row := signals(car)) is not None]
    scales = [
        max(0.02, median(values)) for values in zip(*calibration)
    ]

    def combined(row):
        return max(value / scale for value, scale in zip(row, scales))

    threshold = 4.0
    if calibration:
        baseline = sorted(combined(row) for row in calibration)
        threshold = max(threshold, baseline[int(0.96 * (len(baseline) - 1))])

    scores = []
    flags = []
    for car in test:
        if invalid(car):
            score = 100.0
        else:
            row = signals(car) if calibration else None
            score = combined(row) / threshold if row is not None else 0.0

            # Large departures from the observed range are suspicious even
            # when the predictor is uncertain about this combination.
            for column, (low, high, span) in bounds.items():
                value = car[column]
                excess = max(low - value, value - high, 0.0)
                score = max(score, excess / (0.10 * span))

            if any(car[column] % 1 for column in ("Clndrs", "Model")):
                score = max(score, 2.0)

        scores.append(float(score))
        flags.append(score > 1.0)

    return {"scores": scores, "flags": flags}
