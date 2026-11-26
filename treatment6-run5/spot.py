from math import isfinite

import ezr
from guess import guess


def spot(train, test):
    """train: cars, all columns known. test: cars with all columns present,
    some of which may hold corrupted values (typos) or suspicious Mpg
    claims. Return {"scores": [...], "flags": [...]}: one float per test
    car (higher = more suspicious) and one bool per test car (True =
    suspicious), both in the same order as test."""
    if not train or not test:
        return {"scores": [0.0] * len(test), "flags": [False] * len(test)}

    measurements = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+")
    numeric = (*measurements, "Mpg+")
    categories = ("Clndrs", "Model", "origin")
    observed = {name: {car[name] for car in train} for name in categories}
    values = {name: [car[name] for car in train] for name in numeric}
    bounds = {name: (min(column), max(column)) for name, column in values.items()}
    scales = {
        name: max(ezr.div(ezr.adds(column)), 1.0)
        for name, column in values.items()
    }

    def profile(car):
        return tuple(car[name] / scales[name] for name in measurements)

    def neighbor_distance(point, origin, references):
        # Three neighbors reduce the influence of an isolated matching record.
        distances = sorted(
            sum((a - b) ** 2 for a, b in zip(point, other))
            + (origin != other_origin)
            for other, other_origin in references
        )
        nearest = distances[:3]
        return (sum(nearest) / len(nearest)) ** 0.5 if nearest else 0.0

    def upper_quantile(samples):
        ordered = sorted(samples)
        return ordered[int(0.975 * (len(ordered) - 1))]

    references = [(profile(car), car["origin"]) for car in train]
    distance_limit = max(
        0.5,
        upper_quantile([
            neighbor_distance(point, origin, references[:i] + references[i + 1:])
            for i, (point, origin) in enumerate(references)
        ]),
    )

    # Calibrate MPG errors on cars excluded from the predictor's training data.
    errors = []
    if len(train) > 1:
        for i, car in enumerate(train):
            predicted = guess(train[:i] + train[i + 1:], [car])["mpg"][0]
            errors.append(abs(car["Mpg+"] - predicted))
    mpg_limit = max(5.0, upper_quantile(errors)) if errors else 5.0

    queries = [
        {
            name: (
                car[name]
                if car[name] is not None and isfinite(car[name])
                else None
            )
            for name in ("Clndrs", "Volume", "Model", "origin")
        }
        for car in test
    ]
    predictions = guess(train, queries)["mpg"]

    scores = []
    for car, predicted in zip(test, predictions):
        score = 0.0
        valid_measurements = True
        for name in numeric:
            value = car[name]
            if value is None or not isfinite(value):
                score = max(score, 2.0)
                if name != "Mpg+":
                    valid_measurements = False
                continue

            low, high = bounds[name]
            outside = max(low - value, value - high, 0.0)
            score = max(score, 2.0 * outside / scales[name])

        if any(car[name] not in observed[name] for name in categories):
            score = max(score, 1.25)

        if valid_measurements:
            distance = neighbor_distance(profile(car), car["origin"], references)
            score = max(score, distance / distance_limit)

        mpg = car["Mpg+"]
        if mpg is not None and isfinite(mpg):
            score = max(score, abs(mpg - predicted) / mpg_limit)

        scores.append(float(score))

    return {"scores": scores, "flags": [score > 1.0 for score in scores]}
