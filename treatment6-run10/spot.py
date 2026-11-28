from math import isfinite
from statistics import median

import ezr
from guess import guess


_MEASUREMENTS = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
_CONTEXT = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+")
_MIN_SPREAD = {
    "Clndrs": 1.0,
    "Volume": 12.0,
    "Model": 1.5,
    "Lbs-": 160.0,
    "Acc+": 1.2,
    "Mpg+": 2.5,
}
_FLAG_THRESHOLD = 3.5


def _local_score(table, rows, query, target, prediction=None):
    """Measure how far a value falls from the measurements of similar cars."""
    predictors = [column for index, column in table.cols.items() if index != target]
    neighbors = sorted(
        (
            ezr.dist(
                (
                    ezr.gap(column, query[column.at], row[column.at])
                    for column in predictors
                ),
                len(predictors),
            ),
            row[target],
        )
        for row in rows
    )
    cutoff = neighbors[min(11, len(neighbors) - 1)][0]
    values = [value for distance, value in neighbors if distance <= cutoff]
    center = median(values)
    spread = max(
        _MIN_SPREAD[table.names[target]],
        1.4826 * median(abs(value - center) for value in values),
    )
    value = query[target]
    deviation = abs(value - center)
    if prediction is not None:
        # Allow either the feature-based prediction or the weight-aware
        # neighborhood to explain the claim. Give inflated claims more weight.
        deviation = min(deviation, abs(value - prediction))
        if value < max(center, prediction):
            deviation *= 0.8
    return deviation / spread


def spot(train, test):
    """Return a suspiciousness score and flag for each test car in input order."""
    scores = []
    flags = []
    if not test:
        return {"scores": scores, "flags": flags}

    names = _CONTEXT + ("Mpg+",)
    table = ezr.Tbl([list(names)] + [[car[name] for name in names] for car in train])
    bounds = {}
    for name in _MEASUREMENTS:
        if train:
            values = [car[name] for car in train]
            bounds[name] = (min(values), max(values), set(values))

    predictions = guess(
        train,
        [
            {
                name: car[name] if car[name] is not None and isfinite(car[name]) else None
                for name in ("Clndrs", "Volume", "Model", "origin")
            }
            for car in test
        ],
    )["mpg"]

    for car, prediction in zip(test, predictions):
        score = 0.0
        query = []
        for name in names:
            value = car[name]
            if value is None or not isfinite(value):
                score = max(score, 8.0)
                query.append("?")
                continue

            query.append(value)
            if name == "origin":
                if value not in (1, 2, 3):
                    score = max(score, 8.0)
                continue

            if value <= 0:
                score = max(score, 8.0)
            if name in bounds:
                low, high, observed = bounds[name]
                excess = max(low - value, value - high, 0.0)
                tolerance = max(_MIN_SPREAD[name], 0.08 * (high - low))
                score = max(score, 2.0 * excess / tolerance)
                if name == "Clndrs" and value not in observed:
                    score = max(score, 4.0)
                if name in ("Clndrs", "Model") and value % 1:
                    score = max(score, 4.0)

        reference = [
            row for source, row in zip(train, table.rows)
            if source["car_id"] != car["car_id"]
        ]
        if len(reference) >= 5:
            # Leave the measurement under review out of its own peer search.
            for target, name in enumerate(names[:-1]):
                if name != "origin" and query[target] != "?":
                    score = max(
                        score, _local_score(table, reference, query, target)
                    )
            if query[-1] != "?":
                score = max(
                    score,
                    _local_score(table, reference, query, len(names) - 1, prediction),
                )

        scores.append(float(score))
        flags.append(score >= _FLAG_THRESHOLD)

    return {"scores": scores, "flags": flags}
