from math import isfinite
from statistics import median

from guess import guess


_COLUMNS = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
_CONTINUOUS = ("Volume", "Lbs-", "Acc+", "Mpg+")
_GOALS = ("Lbs-", "Acc+", "Mpg+")
_RESIDUAL_FLOORS = (150.0, 1.5, 3.0)


def _valid(column, value):
    if not isinstance(value, (int, float)) or not isfinite(value):
        return False
    if column == "origin":
        return value in (1, 2, 3)
    if column == "Clndrs":
        return value in (3, 4, 5, 6, 8)
    if column == "Model":
        return 70 <= value <= 82 and value == int(value)
    return value > 0


def _range(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    low_quartile = median(ordered[:middle] or ordered)
    high_quartile = median(ordered[middle:] or ordered)
    return ordered[0], ordered[-1], max(1.0, high_quartile - low_quartile)


def _range_score(value, limits):
    low, high, spread = limits
    gap = max(low - value, value - high, 0.0)
    if gap == 0:
        return 0.0
    return 0.75 + 2.5 * gap / spread


def _predictions(reference, queries):
    weight_model = [dict(car, **{"Mpg+": car["Lbs-"]}) for car in reference]
    acceleration_model = [dict(car, **{"Mpg+": car["Acc+"]}) for car in reference]
    weights = guess(weight_model, queries)["mpg"]
    accelerations = guess(acceleration_model, queries)["mpg"]
    engine_mpg = guess(reference, queries)["mpg"]

    # The neighbor model can also compare fuel economy at similar curb weights.
    weight_mpg_model = [dict(car, Volume=car["Lbs-"] / 12) for car in reference]
    weight_queries = [
        dict(car, Volume=car["Lbs-"] / 12 if car["Lbs-"] is not None else None)
        for car in queries
    ]
    weight_mpg = guess(weight_mpg_model, weight_queries)["mpg"]
    return [
        (weight, acceleration, engine if car["Lbs-"] is None else (engine + by_weight) / 2)
        for car, weight, acceleration, engine, by_weight in zip(
            queries, weights, accelerations, engine_mpg, weight_mpg
        )
    ]


def _residuals(car, predictions):
    for column, prediction in zip(_GOALS, predictions):
        value = car[column]
        if value is None:
            yield 0.0
            continue
        difference = value - prediction
        # Give extra weight to MPG claims above the estimate.
        yield abs(difference) * (0.8 if column == "Mpg+" and difference < 0 else 1.0)


def _residual_limits(train):
    samples = [[], [], []]
    fold_count = min(5, len(train))
    for fold in range(fold_count):
        held_out = train[fold::fold_count]
        reference = [
            car for index, car in enumerate(train) if index % fold_count != fold
        ]
        for car, predictions in zip(held_out, _predictions(reference, held_out)):
            for sample, error in zip(samples, _residuals(car, predictions)):
                sample.append(error)

    limits = []
    for sample, floor in zip(samples, _RESIDUAL_FLOORS):
        center = median(sample)
        deviation = median(abs(error - center) for error in sample)
        ordered = sorted(sample)
        upper_tail = ordered[int(0.98 * (len(ordered) - 1))]
        limits.append(max(floor, upper_tail, center + 5 * deviation))
    return limits


def spot(train, test):
    """Score unusual measurements and fuel-economy claims in test order."""
    if not test:
        return {"scores": [], "flags": []}

    ranges = {
        column: _range([car[column] for car in train])
        for column in _CONTINUOUS
    } if train else {}

    volumes_by_cylinders = {}
    for car in train:
        volumes_by_cylinders.setdefault(car["Clndrs"], []).append(car["Volume"])
    cylinder_ranges = {
        cylinders: _range(volumes)
        for cylinders, volumes in volumes_by_cylinders.items()
        if len(volumes) >= 8
    }

    scores = []
    queries = []
    for car in test:
        query = {}
        score = 0.0
        for column in _COLUMNS:
            value = car[column]
            if not _valid(column, value):
                score = max(score, 2.0)
                value = None
            elif column in ranges:
                score = max(score, _range_score(value, ranges[column]))
            query[column] = value

        volume = query["Volume"]
        cylinders = query["Clndrs"]
        if volume is not None and cylinders in cylinder_ranges:
            score = max(score, _range_score(volume, cylinder_ranges[cylinders]))

        # Bound the inputs to the prediction model after scoring their raw values.
        for column in ("Volume", "Lbs-"):
            if query[column] is not None and column in ranges:
                low, high, _ = ranges[column]
                query[column] = min(high, max(low, query[column]))
        queries.append(query)
        scores.append(float(score))

    if len(train) >= 2:
        limits = _residual_limits(train)
        training_ids = {car["car_id"] for car in train}
        predictions = _predictions(train, queries)
        for index, (car, query) in enumerate(zip(test, queries)):
            car_id = car["car_id"]
            if car_id in training_ids:
                reference = [example for example in train if example["car_id"] != car_id]
                predictions[index] = _predictions(reference, [query])[0]

            measured = {column: car[column] if query[column] is not None else None
                        for column in _GOALS}
            scores[index] = max(
                scores[index],
                *(error / limit for error, limit in zip(
                    _residuals(measured, predictions[index]), limits
                )),
            )

    return {"scores": scores, "flags": [score > 1.0 for score in scores]}
