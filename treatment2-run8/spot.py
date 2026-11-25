from math import isfinite

from guess import guess


def spot(train, test):
    """Score unusual measurements and MPG claims against known cars."""
    if not test:
        return {"scores": [], "flags": []}

    numeric = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    discrete = ("Clndrs", "Model", "origin")
    required = (*numeric, "origin")
    bounds = {}
    for name in numeric:
        values = [car[name] for car in train]
        if values:
            low, high = min(values), max(values)
            bounds[name] = (low, high, high - low or max(abs(low), 1.0))

    observed = {name: {car[name] for car in train} for name in discrete}
    volume_by_cylinders = {}
    for car in train:
        volume_by_cylinders.setdefault(car["Clndrs"], []).append(car["Volume"])
    volume_bounds = {
        cylinders: (min(values), max(values))
        for cylinders, values in volume_by_cylinders.items()
        if len(values) >= 5
    }

    def valid(value):
        return isinstance(value, (int, float)) and isfinite(value)

    def measurement_score(car):
        if any(not valid(car.get(name)) for name in required):
            return 2.0

        score = 0.0
        for name in discrete:
            value = car[name]
            if value != int(value) or value <= 0:
                score = 2.0
            elif observed[name] and value not in observed[name]:
                score = max(score, 1.0)

        for name in numeric:
            value = car[name]
            if value <= 0:
                score = max(score, 2.0)
            if name in bounds:
                low, high, span = bounds[name]
                excess = max(low - value, value - high, 0.0)
                score = max(score, excess / (0.05 * span))

        cylinder_range = volume_bounds.get(car["Clndrs"])
        if cylinder_range is not None:
            low, high = cylinder_range
            excess = max(low - car["Volume"], car["Volume"] - high, 0.0)
            score = max(score, excess / max(15.0, 0.15 * (high - low)))

        return score

    scores = [measurement_score(car) for car in test]

    # Reuse the feature-based MPG predictor for each measured response.
    # Leave each training car out of its own prediction when calibrating.
    if len(train) >= 8:
        features = ("Clndrs", "Volume", "Model", "origin")
        queries = [
            (index, car)
            for index, car in enumerate(test)
            if all(valid(car.get(name)) for name in features)
        ]
        if queries:
            for name, minimum_error, quantile in (
                ("Mpg+", 5.0, 0.975),
                ("Lbs-", 325.0, 0.99),
                ("Acc+", 2.5, 0.99),
            ):
                reference = (
                    train if name == "Mpg+"
                    else [{**car, "Mpg+": car[name]} for car in train]
                )
                errors = []
                for index, car in enumerate(reference):
                    others = reference[:index] + reference[index + 1:]
                    predicted = guess(others, [car])["mpg"][0]
                    errors.append(abs(car["Mpg+"] - predicted))

                errors.sort()
                cutoff = max(minimum_error, errors[int(quantile * len(errors))])
                predictions = guess(reference, [car for _, car in queries])["mpg"]
                for (index, car), predicted in zip(queries, predictions):
                    if valid(car.get(name)):
                        scores[index] = max(
                            scores[index], abs(car[name] - predicted) / cutoff
                        )

    return {
        "scores": [float(score) for score in scores],
        "flags": [score >= 1.0 for score in scores],
    }
