from math import isfinite
from statistics import median

from guess import guess


def spot(train, test):
    """Score unusual measurements and MPG claims in test order."""
    numeric = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    categorical = ("Clndrs", "Model", "origin")
    goals = ("Lbs-", "Acc+", "Mpg+")
    flag_at = 3.5

    if not test:
        return {"scores": [], "flags": []}

    def valid(value):
        return value is not None and value > 0 and isfinite(value)

    observed = {name: {car[name] for car in train} for name in categorical}
    bounds = {}
    for name in numeric:
        values = sorted(car[name] for car in train if valid(car[name]))
        if values:
            midpoint = len(values) // 2
            lower_quartile = median(values[:midpoint] or values)
            upper_quartile = median(values[(len(values) + 1) // 2:] or values)
            scale = max(
                (upper_quartile - lower_quartile) / 1.35,
                (values[-1] - values[0]) / 6.0,
                0.01 * median(values),
            )
            bounds[name] = (values[0], values[-1], scale)

    volumes = {}
    for car in train:
        if valid(car["Volume"]):
            volumes.setdefault(car["Clndrs"], []).append(car["Volume"])
    volume_bounds = {
        cylinders: (min(values), max(values))
        for cylinders, values in volumes.items()
        if len(values) >= 5
    }

    # Use the same predictor for each measured goal. Calibrate its errors on
    # held-out training rows so an exact match cannot predict its own value.
    calibration = {}
    models = {}
    floors = {"Lbs-": 180.0, "Acc+": 1.25, "Mpg+": 2.0}
    if len(train) >= 2:
        for goal in goals:
            model = [
                {**car, "Mpg+": car[goal]}
                for car in train
                if all(valid(car[name]) for name in ("Clndrs", "Volume", "Model", goal))
            ]
            if len(model) < 2:
                continue

            residuals = []
            for index, car in enumerate(model):
                reference = model[:index] + model[index + 1:]
                prediction = guess(reference, [car])["mpg"][0]
                residuals.append(car["Mpg+"] - prediction)

            center = median(residuals)
            spread = 1.4826 * median(abs(error - center) for error in residuals)
            calibration[goal] = (center, max(spread, floors[goal]))
            models[goal] = (
                model,
                {car["car_id"]: index for index, car in enumerate(model)},
            )

    scores = []
    for car in test:
        score = 0.0
        for name in numeric:
            value = car[name]
            if not valid(value):
                score = max(score, 10.0)
            elif name in bounds:
                low, high, scale = bounds[name]
                outside = max(low - value, value - high)
                if outside > 0:
                    score = max(score, 2.5 + outside / scale)

        for name in categorical:
            value = car[name]
            if value is None or (observed[name] and value not in observed[name]):
                score = max(score, 5.0 if name != "Model" else 4.0)

        volume = car["Volume"]
        if valid(volume) and car["Clndrs"] in volume_bounds:
            low, high = volume_bounds[car["Clndrs"]]
            outside = max(low - volume, volume - high)
            if outside > 0:
                tolerance = max(0.1 * (high - low), 0.08 * low)
                score = max(score, 2.0 + outside / tolerance)

        if all(valid(car[name]) for name in ("Clndrs", "Volume", "Model")):
            for goal, (model, indices) in models.items():
                if not valid(car[goal]):
                    continue
                index = indices.get(car["car_id"])
                reference = model if index is None else model[:index] + model[index + 1:]
                prediction = guess(reference, [car])["mpg"][0]
                center, scale = calibration[goal]
                score = max(score, abs(car[goal] - prediction - center) / scale)

        scores.append(float(score))

    return {"scores": scores, "flags": [score >= flag_at for score in scores]}
