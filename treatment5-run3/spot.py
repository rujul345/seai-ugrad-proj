from math import isfinite
from statistics import median

import ezr


def spot(train, test):
    """Score unusual measurements and MPG claims against comparable cars."""
    names = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
    weights = (0.55, 1.2, 0.9, 0.25, 1.2, 0.35)
    minimum_spreads = {
        "Clndrs": 0.75,
        "Volume": 12.0,
        "Model": 1.5,
        "Lbs-": 175.0,
        "Acc+": 1.5,
        "Mpg+": 4.0,
    }
    table = ezr.Tbl([list(names), *[[car[name] for name in names] for car in train]])
    origin = table.cols[3]
    bounds = {}
    for at, col in table.cols.items():
        if at != origin.at and table.rows:
            values = [row[at] for row in table.rows]
            bounds[at] = (min(values), max(values), ezr.div(col))

    scores = []
    flags = []
    for car in test:
        query = [car[name] for name in names]
        invalid = {
            at for at, value in enumerate(query)
            if not isinstance(value, (int, float)) or not isfinite(value)
        }
        score = 6.0 if invalid else 0.0
        if origin.at not in invalid and origin.n and query[origin.at] not in origin.has:
            score = max(score, 6.0)

        for at, (low, high, spread) in bounds.items():
            if at in invalid:
                continue

            value = query[at]
            floor = minimum_spreads[names[at]]
            if value <= 0:
                score = max(score, 6.0)

            # Allow for ordinary variation beyond the training extrema.
            outside = max(low - value, value - high, 0.0)
            score = max(score, outside / max(floor, 0.35 * spread))

            # Hold out the measurement being checked. MPG never determines
            # which peers are used to judge a car.
            predictors = [
                (col, weight) for col, weight in zip(table.x, weights)
                if col.at != at and col.at not in invalid
            ]
            if len(table.rows) < 5 or not predictors:
                continue

            neighbors = sorted(
                (
                    sum(
                        weight * ezr.gap(col, query[col.at], row[col.at]) ** 2
                        for col, weight in predictors
                    ),
                    row[at],
                )
                for row in table.rows
            )
            cutoff = neighbors[min(7, len(neighbors) - 1)][0]
            nearby = [observed for distance, observed in neighbors if distance <= cutoff]
            center = median(nearby)
            mad = median(abs(observed - center) for observed in nearby)
            local_spread = max(floor, 1.4826 * mad)
            deviation = abs(value - center) / local_spread

            # A nearby observed value is evidence that the measurement can occur.
            if min(nearby) <= value <= max(nearby):
                deviation = min(deviation, 2.5)
            score = max(score, deviation)

        scores.append(float(score))
        flags.append(score >= 3.0)

    return {"scores": scores, "flags": flags}
