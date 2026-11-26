from math import isfinite

from guess import guess


def spot(train, test):
    """Return a suspicion score and flag for each test car, in input order."""
    columns = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
    scores = [0.0] * len(test)
    if not test:
        return {"scores": scores, "flags": []}

    def valid(name, value):
        if value is None or not isfinite(value) or value <= 0:
            return False
        if name == "origin":
            return value in (1, 2, 3)
        if name == "Model":
            return 70 <= value <= 82 and value == int(value)
        if name == "Clndrs":
            return value == int(value)
        return True

    for index, car in enumerate(test):
        if any(not valid(name, car[name]) for name in columns):
            scores[index] = 2.0

    # Score departures beyond the yard's observed range. Use a central
    # spread to leave room for unfamiliar but plausible measurements.
    for name in ("Clndrs", "Volume", "Lbs-", "Acc+", "Mpg+"):
        values = sorted(car[name] for car in train)
        if not values:
            continue
        last = len(values) - 1
        spread = values[9 * last // 10] - values[last // 10]
        allowance = max(1.0, 0.10 * spread, 0.05 * values[last // 2])
        for index, car in enumerate(test):
            value = car[name]
            if valid(name, value):
                excess = max(0.0, values[0] - value, value - values[-1])
                scores[index] = max(scores[index], excess / allowance)

    # Present each measurement to guess as its response column. The other
    # measurements supply context, with origin kept in the symbolic slot.
    predictors = {
        "Clndrs": ("Volume", "Lbs-", "Model", "origin"),
        "Volume": ("Clndrs", "Lbs-", "Model", "origin"),
        "Lbs-": ("Volume", "Clndrs", "Model", "origin"),
        "Acc+": ("Lbs-", "Volume", "Model", "origin"),
        "Mpg+": ("Lbs-", "Volume", "Model", "origin"),
    }
    minimum_error = {
        "Clndrs": 1.0,
        "Volume": 15.0,
        "Lbs-": 200.0,
        "Acc+": 1.5,
        "Mpg+": 5.0,
    }

    def project(car, inputs):
        return {
            slot: car[name] if valid(name, car[name]) else None
            for slot, name in zip(("Clndrs", "Volume", "Model", "origin"), inputs)
        }

    if len(train) >= 8:
        ordered = sorted(train, key=lambda car: car["car_id"])
        for name, inputs in predictors.items():
            known = [
                {**project(car, inputs), "Mpg+": car[name]} for car in ordered
            ]

            # Calibrate on held-out predictions so exact training matches
            # cannot make ordinary prediction errors look suspicious.
            errors = []
            for fold in range(5):
                held_out = known[fold::5]
                reference = [
                    row for index, row in enumerate(known) if index % 5 != fold
                ]
                predicted = guess(reference, held_out)["mpg"]
                errors.extend(
                    row["Mpg+"] - estimate
                    for row, estimate in zip(held_out, predicted)
                )

            absolute = sorted(abs(error) for error in errors)
            limit = max(minimum_error[name], absolute[97 * len(absolute) // 100])
            upper_limit = limit
            if name == "Mpg+":
                # An unusually high claim merits more scrutiny than an
                # equally large shortfall.
                upper = sorted(errors)
                upper_limit = max(minimum_error[name], upper[95 * len(upper) // 100])

            predicted = guess(known, [project(car, inputs) for car in test])["mpg"]
            for index, (car, estimate) in enumerate(zip(test, predicted)):
                value = car[name]
                if valid(name, value):
                    error = value - estimate
                    scale = upper_limit if error > 0 else limit
                    scores[index] = max(scores[index], abs(error) / scale)

    return {"scores": scores, "flags": [score > 1.0 for score in scores]}
