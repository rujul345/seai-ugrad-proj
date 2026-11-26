from math import isfinite
from statistics import median

import ezr
from guess import guess


def spot(train, test):
    """Score unusual measurements and MPG claims against the training cars."""
    features = ("Clndrs", "Volume", "Model", "origin")
    names = (*features, "Lbs-", "Acc+", "Mpg+")
    mpg = "Mpg+"
    origin = "origin"

    if not test:
        return {"scores": [], "flags": []}
    if not train:
        return {"scores": [0.0 for _ in test], "flags": [False for _ in test]}

    rows = [[car[name] for name in names] for car in train]
    table = ezr.Tbl([list(names), *rows])
    ids = [car["car_id"] for car in train]

    def valid(name, value):
        if value is None:
            return False
        if name == origin:
            return value in (1, 2, 3)
        return isfinite(value)

    def local_errors(row, peers):
        errors = {}
        for col in table.cols.values():
            at, name = col.at, col.txt
            if name == origin or row[at] == "?":
                continue

            # Predict each measurement from the other measurements.
            # MPG never determines which cars are comparable.
            context = [
                other for other in table.cols.values()
                if other.at != at and other.txt != mpg
                and row[other.at] != "?"
            ]
            if not context or not peers:
                continue

            distances = sorted(
                (
                    sum(
                        (0.15 if other.txt == origin else 1.0)
                        * ezr.gap(other, row[other.at], peer[other.at]) ** 2
                        for other in context
                    ),
                    peer[at],
                )
                for peer in peers
            )
            cutoff = distances[min(7, len(distances) - 1)][0]
            expected = median(value for distance, value in distances
                              if distance <= cutoff)
            errors[name] = abs(row[at] - expected)
        return errors

    def mpg_error(car, reference):
        expected = guess(reference, [car])["mpg"][0]
        return abs(car[mpg] - expected)

    # Calibrate both types of residual with predictions on held-out cars.
    residuals = {name: [] for name in names if name != origin}
    residuals["feature_mpg"] = []
    for i, (car, row) in enumerate(zip(train, rows)):
        peers = rows[:i] + rows[i + 1:]
        if peers:
            for name, error in local_errors(row, peers).items():
                residuals[name].append(error)
            residuals["feature_mpg"].append(
                mpg_error(car, train[:i] + train[i + 1:])
            )

    def upper_tail(values):
        if not values:
            return 0.0
        ordered = sorted(values)
        return ordered[int(0.975 * (len(ordered) - 1))]

    spreads = {
        col.txt: ezr.div(col)
        for col in table.cols.values()
        if col.txt != origin
    }
    limits = {
        name: max(1.0, 0.15 * spreads[name], 1.2 * upper_tail(residuals[name]))
        for name in spreads
    }
    mpg_limit = max(1.0, 0.15 * spreads[mpg],
                    1.2 * upper_tail(residuals["feature_mpg"]))
    ranges = {
        name: (min(car[name] for car in train), max(car[name] for car in train))
        for name in spreads
    }
    cylinders = {car["Clndrs"] for car in train}

    scores = []
    for car in test:
        row = [car[name] if valid(name, car[name]) else "?" for name in names]
        score = 2.0 if "?" in row else 0.0

        for name, value in zip(names, row):
            if value == "?" or name == origin:
                continue
            if (
                (name == "Clndrs" and value not in cylinders)
                or (name == "Model" and value != int(value))
                or value <= 0
            ):
                score = max(score, 2.0)
            low, high = ranges[name]
            excess = max(low - value, value - high, 0.0)
            score = max(score, excess / max(1.0, 0.4 * spreads[name]))

        car_id = car["car_id"]
        peers = [row_i for id_i, row_i in zip(ids, rows) if id_i != car_id]
        for name, error in local_errors(row, peers).items():
            score = max(score, error / limits[name])

        if peers and row[-1] != "?":
            reference = [other for other in train if other["car_id"] != car_id]
            query = {
                name: None if value == "?" else value
                for name, value in zip(names, row)
            }
            score = max(score, mpg_error(query, reference) / mpg_limit)

        scores.append(float(score))

    return {"scores": scores, "flags": [score > 1.0 for score in scores]}
