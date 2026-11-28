from heapq import nsmallest
from math import isfinite
from statistics import median

import ezr
from guess import guess


_FEATURES = ("Clndrs", "Volume", "Model", "origin")
_NUMERIC = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
_COLUMNS = (*_FEATURES, "Lbs-", "Acc+", "Mpg+")
_PEER_FEATURES = {
    "Volume": ("Clndrs", "Model", "origin", "Lbs-"),
    "Lbs-": ("Clndrs", "Volume", "Model", "origin"),
    "Acc+": ("Clndrs", "Volume", "Model", "origin", "Lbs-"),
    "Mpg+": ("Clndrs", "Volume", "Model", "origin", "Lbs-"),
}


def spot(train, test):
    """Return one suspicion score and flag per test car, in input order."""
    if not test:
        return {"scores": [], "flags": []}

    rows = [[car[name] for name in _COLUMNS] for car in train]
    table = ezr.Tbl([_COLUMNS, *rows])
    indices = {name: index for index, name in enumerate(_COLUMNS)}
    cylinders = {car["Clndrs"] for car in train}
    ranges = {}
    for name in _NUMERIC:
        if rows:
            index = indices[name]
            values = [row[index] for row in rows]
            ranges[name] = min(values), max(values), ezr.div(table.cols[index])

    scores = []
    for car in test:
        score = 0.0
        query = []
        for name in _COLUMNS:
            value = car[name]
            valid = (
                value in (1, 2, 3) if name == "origin"
                else value is not None and isfinite(value) and value > 0
            )
            query.append(value if valid else "?")
            if not valid:
                score = max(score, 8.0)
                continue

            if name in ("Clndrs", "Model") and value != int(value):
                score = max(score, 6.0)
            if name == "Clndrs" and cylinders and value not in cylinders:
                score = max(score, 5.0)
            if name in ranges:
                low, high, spread = ranges[name]
                excess = max(low - value, value - high, 0.0)
                score = max(score, excess / max(spread, 1.0) * 4.0)

        reference = [
            row for original, row in zip(train, rows)
            if original["car_id"] != car["car_id"]
        ]
        if len(reference) >= 5:
            for name, predictors in _PEER_FEATURES.items():
                target = indices[name]
                value = query[target]
                columns = [
                    table.cols[indices[predictor]]
                    for predictor in predictors
                    if query[indices[predictor]] != "?"
                ]
                if value == "?" or len(columns) < 3:
                    continue

                neighbors = nsmallest(
                    11,
                    reference,
                    key=lambda row: ezr.dist(
                        (ezr.gap(col, query[col.at], row[col.at]) for col in columns),
                        len(columns),
                    ),
                )
                measurements = [row[target] for row in neighbors]
                center = median(measurements)
                mad = median(abs(measurement - center) for measurement in measurements)
                spread = max(1.4826 * mad, ranges[name][2] * 0.3, 1.0)
                deviation = abs(value - center)
                if name == "Mpg+":
                    # MPG is recorded in coarse bands. Allow half a band before
                    # scoring a departure, and cross-check high claims with guess.
                    deviation = max(0.0, deviation - 2.5)
                    if all(query[indices[feature]] != "?" for feature in _FEATURES):
                        known = [row for row in train if row["car_id"] != car["car_id"]]
                        predicted = guess(known, [car])["mpg"][0]
                        high_claim = value - (center + predicted) / 2
                        deviation = max(deviation, 1.25 * (high_claim - 2.5))
                score = max(score, deviation / spread)

        scores.append(float(score))

    return {"scores": scores, "flags": [score >= 3.5 for score in scores]}
