from math import isfinite

from guess import guess


_NUMERIC = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
_FEATURES = ("Clndrs", "Volume", "Model", "origin")
_RESIDUAL_FLOORS = {
    "Volume": 30.0,
    "Lbs-": 350.0,
    "Acc+": 3.0,
    "Mpg+": 7.0,
}


def _quantile(values, fraction):
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def _predict(train, test):
    predictions = {}
    for target in _RESIDUAL_FLOORS:
        if target == "Volume":
            # Use weight as the displacement proxy so the measured
            # displacement cannot participate in its own prediction.
            examples = [
                dict(car, Volume=car["Lbs-"], **{"Mpg+": car[target]})
                for car in train
            ]
            queries = [dict(car, Volume=car["Lbs-"]) for car in test]
        elif target == "Mpg+":
            examples = train
            queries = test
        else:
            examples = [dict(car, **{"Mpg+": car[target]}) for car in train]
            queries = test
        predictions[target] = guess(examples, queries)["mpg"]

    return predictions


def spot(train, test):
    """Score unusual measurements and fuel-economy claims in test order."""
    if not test:
        return {"scores": [], "flags": []}

    bounds = {
        column: (min(car[column] for car in train),
                 max(car[column] for car in train))
        for column in _NUMERIC
    } if train else {}
    origins = {car["origin"] for car in train}
    cylinders = {car["Clndrs"] for car in train}
    limits = dict(_RESIDUAL_FLOORS)

    if len(train) >= 20:
        # Calibrate on held-out cars to account for ordinary prediction errors.
        rows = sorted(train, key=lambda car: car["car_id"])
        errors = {column: [] for column in limits}
        for fold in range(5):
            held_out = rows[fold::5]
            reference = [car for index, car in enumerate(rows) if index % 5 != fold]
            estimates = _predict(reference, held_out)
            for column, predictions in estimates.items():
                errors[column].extend(
                    abs(car[column] - prediction)
                    for car, prediction in zip(held_out, predictions)
                )
        for column, residuals in errors.items():
            limits[column] = max(limits[column], _quantile(residuals, 0.98))

    scores = [0.0 for _ in test]
    eligible = []
    query_rows = []
    for index, car in enumerate(test):
        invalid = set()
        for column in _NUMERIC:
            value = car.get(column)
            if value is None or not isfinite(value) or value <= 0:
                invalid.add(column)
                scores[index] = max(scores[index], 4.0)
                continue

            if column in ("Clndrs", "Model") and value != int(value):
                scores[index] = max(scores[index], 2.0)
            if column in bounds:
                low, high = bounds[column]
                excess = max(low - value, value - high, 0.0)
                if excess:
                    scale = max(0.10 * (high - low), 0.05 * abs(low), 1.0)
                    scores[index] = max(scores[index], 0.75 + excess / scale)

        if car.get("origin") is None or (origins and car["origin"] not in origins):
            scores[index] = max(scores[index], 2.0)
        if cylinders and car.get("Clndrs") not in cylinders:
            scores[index] = max(scores[index], 1.25)

        if train and not invalid.intersection(_FEATURES):
            # Keep extreme inputs from dominating the conditional estimates.
            query = dict(car, origin=car.get("origin"))
            for column in ("Clndrs", "Volume", "Model", "Lbs-"):
                low, high = bounds[column]
                value = low if column in invalid else car[column]
                query[column] = min(high, max(low, value))
            eligible.append((index, invalid))
            query_rows.append(query)

    if query_rows:
        predictions = _predict(train, query_rows)
        for column, estimates in predictions.items():
            for (index, invalid), estimate in zip(eligible, estimates):
                if column in invalid or (column == "Volume" and "Lbs-" in invalid):
                    continue
                residual = abs(test[index][column] - estimate)
                scores[index] = max(scores[index], residual / limits[column])

    return {"scores": scores, "flags": [score >= 1.0 for score in scores]}
