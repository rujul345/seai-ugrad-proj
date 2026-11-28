from math import isfinite
from statistics import median

import ezr
from guess import guess


_COLUMNS = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
_MEASUREMENTS = ("Volume", "Lbs-", "Acc+")
_MIN_SPREAD = {"Volume": 12.0, "Lbs-": 100.0, "Acc+": 1.0, "Mpg+": 3.0}
_CONTEXT = {
    "Volume": ("Clndrs", "Model", "origin", "Lbs-"),
    "Lbs-": ("Clndrs", "Volume", "Model", "origin"),
    "Acc+": ("Clndrs", "Volume", "Model", "Lbs-"),
    "Mpg+": ("Clndrs", "Volume", "Model", "origin", "Lbs-"),
}


def _valid(name, value):
    if value is None or not isfinite(value):
        return False
    if name == "origin":
        return value in (1, 2, 3)
    if name == "Clndrs":
        return value in (3, 4, 5, 6, 8)
    if name == "Model":
        return 70 <= value <= 82 and value == int(value)
    return value > 0


def spot(train, test):
    """Return anomaly scores and flags in test order."""
    if not test:
        return {"scores": [], "flags": []}

    positions = {name: index for index, name in enumerate(_COLUMNS)}
    contexts = {
        name: tuple(positions[field] for field in fields)
        for name, fields in _CONTEXT.items()
    }

    def row_for(car):
        return [
            car[name] if _valid(name, car[name]) else "?"
            for name in _COLUMNS
        ]

    training_rows = [row_for(car) for car in train]
    scores = []

    for car in test:
        query = row_for(car)
        score = 4.0 * query.count("?")
        reference = [
            (known, row)
            for known, row in zip(train, training_rows)
            if known["car_id"] != car["car_id"]
        ]
        if not reference:
            scores.append(score)
            continue

        reference_cars, rows = zip(*reference)
        table = ezr.Tbl([list(_COLUMNS), *rows])

        for name in (*_MEASUREMENTS, "Mpg+"):
            index = positions[name]
            value = query[index]
            if value == "?":
                continue

            context = [at for at in contexts[name] if query[at] != "?"]
            neighbors = []
            for row in rows:
                if row[index] == "?":
                    continue
                distance = sum(
                    ezr.gap(table.cols[at], query[at], row[at]) ** 2
                    for at in context
                )
                neighbors.append((distance, row[index]))
            if not neighbors:
                continue

            values = [observed for _, observed in neighbors]
            floor = _MIN_SPREAD[name]
            outside = max(min(values) - value, value - max(values), 0.0)
            score = max(score, outside / floor)

            if len(neighbors) < 5 or len(context) < 2:
                continue

            neighbors.sort(key=lambda item: item[0])
            cutoff = neighbors[min(12, len(neighbors)) - 1][0]
            nearby = [observed for distance, observed in neighbors if distance <= cutoff]
            center = median(nearby)
            spread = max(floor, 1.4826 * median(abs(x - center) for x in nearby))

            if name == "Mpg+" and all(query[at] != "?" for at in range(4)):
                predicted = guess(reference_cars, [car])["mpg"][0]
                center = (center + predicted) / 2.0

            score = max(score, abs(value - center) / spread)

        scores.append(float(score))

    return {"scores": scores, "flags": [score >= 3.5 for score in scores]}
