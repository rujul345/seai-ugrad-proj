from math import inf, isfinite

from guess import guess


_COLUMNS = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
_INPUTS = _COLUMNS[:4]
_CONTINUOUS = ("Volume", "Lbs-", "Acc+", "Mpg+")
_VALID_CYLINDERS = {3, 4, 5, 6, 8}
_VALID_ORIGINS = {1, 2, 3}


def _valid(car):
    if any(
        car[column] is None or not isfinite(car[column])
        for column in _COLUMNS
    ):
        return False
    return (
        car["Clndrs"] in _VALID_CYLINDERS
        and car["origin"] in _VALID_ORIGINS
        and 70 <= car["Model"] <= 82
        and car["Model"] == int(car["Model"])
        and all(car[column] > 0 for column in _CONTINUOUS)
    )


def _quantile(values, fraction):
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def _predict(reference, cars, target):
    if target == "Mpg+":
        # Weight provides a second estimate when cars with similar engines
        # have different fuel consumption.
        engine_mpg = guess(reference, cars)["mpg"]
        weight_mpg = guess(
            [dict(car, Volume=car["Lbs-"]) for car in reference],
            [dict(car, Volume=car["Lbs-"]) for car in cars],
        )["mpg"]
        return [
            0.5 * (engine + weight) for engine, weight in zip(engine_mpg, weight_mpg)
        ]

    if target == "Volume":
        # Use weight in place of displacement when predicting displacement.
        examples = [
            dict(car, Volume=car["Lbs-"], **{"Mpg+": car[target]})
            for car in reference
        ]
        return guess(examples, [dict(car, Volume=car["Lbs-"]) for car in cars])["mpg"]

    examples = [dict(car, **{"Mpg+": car[target]}) for car in reference]
    return guess(examples, cars)["mpg"]


def _residual_limits(reference, target, minimum):
    residuals = []
    fold_count = min(5, len(reference))
    for fold in range(fold_count):
        validation = reference[fold::fold_count]
        fitting = [
            car for index, car in enumerate(reference) if index % fold_count != fold
        ]
        predictions = _predict(fitting, validation, target)
        residuals.extend(
            car[target] - predicted for car, predicted in zip(validation, predictions)
        )

    # Calibrate against held-out cars so fitted training errors do not make
    # ordinary variation look suspicious. Use a lower cutoff for MPG claims.
    upper_fraction = 0.95 if target == "Mpg+" else 0.98
    lower = max(minimum, -_quantile(residuals, 0.02))
    upper = max(minimum, _quantile(residuals, upper_fraction))
    return lower, upper


def spot(train, test):
    """Return a suspicion score and flag for each test car in input order."""
    if not test:
        return {"scores": [], "flags": []}

    scores = [0.0 if _valid(car) else inf for car in test]
    valid_indices = [index for index, score in enumerate(scores) if score == 0.0]
    if train and valid_indices:
        reference = sorted(train, key=lambda car: car["car_id"])
        bounds = {
            column: (
                min(car[column] for car in reference),
                max(car[column] for car in reference),
            )
            for column in _CONTINUOUS
        }

        for index in valid_indices:
            car = test[index]
            for column, (low, high) in bounds.items():
                excess = max(low - car[column], car[column] - high, 0.0)
                tolerance = max(1.0, 0.08 * (high - low))
                scores[index] = max(scores[index], excess / tolerance)

        if len(reference) >= 10:
            observed = [test[index] for index in valid_indices]
            # Limit the influence of out-of-range predictors. Their original
            # values are still used to score range violations and residuals.
            predictors = [
                {
                    **{column: car[column] for column in _INPUTS},
                    "Volume": min(max(car["Volume"], bounds["Volume"][0]), bounds["Volume"][1]),
                    "Lbs-": min(max(car["Lbs-"], bounds["Lbs-"][0]), bounds["Lbs-"][1]),
                }
                for car in observed
            ]
            minimums = {"Volume": 30.0, "Lbs-": 350.0, "Acc+": 3.0, "Mpg+": 5.0}
            for column, minimum in minimums.items():
                lower, upper = _residual_limits(reference, column, minimum)
                predictions = _predict(reference, predictors, column)
                for index, car, predicted in zip(valid_indices, observed, predictions):
                    residual = car[column] - predicted
                    score = residual / upper if residual >= 0 else -residual / lower
                    scores[index] = max(scores[index], score)

    # Keep invalid measurements above the modeled scores and return finite
    # floats for consumers that serialize the result.
    scores = [float(min(score, 1_000_000.0)) for score in scores]
    return {"scores": scores, "flags": [score > 1.0 for score in scores]}
