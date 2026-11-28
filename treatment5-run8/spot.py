from math import isfinite
from statistics import median

import ezr


def spot(train, test):
    """Score unusual measurements and fuel-economy claims in test order."""
    names = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
    floors = (0.75, 12.0, 1.5, None, 140.0, 1.0, 3.0)
    # Model years have a meaningful range but vary widely among similar cars.
    local_targets = (0, 1, 4, 5, 6)
    context_weights = (1.0, 1.5, 1.0, 0.08, 1.5, 0.6, 0.8)

    def row_for(car):
        row = []
        for at, name in enumerate(names):
            value = car[name]
            valid = isinstance(value, (int, float)) and isfinite(value)
            if valid:
                valid = value > 0
                if at in (0, 2):
                    valid = valid and value == int(value)
                elif at == 3:
                    valid = value in (1, 2, 3)
            row.append(value if valid else "?")
        return row

    if not test:
        return {"scores": [], "flags": []}

    rows = [row_for(car) for car in train]
    table = ezr.Tbl([list(names), *rows])
    bounds = {}
    for at, floor in enumerate(floors):
        if floor is not None:
            known = [row[at] for row in rows if row[at] != "?"]
            if known:
                bounds[at] = (min(known), max(known))

    def local_scores(row, excluded_index=None):
        comparisons = []
        for index, example in enumerate(rows):
            if index == excluded_index:
                continue
            gaps = [
                context_weights[at] * ezr.gap(column, row[at], example[at]) ** 2
                if row[at] != "?" and example[at] != "?" else 0.0
                for at, column in table.cols.items()
            ]
            comparisons.append((sum(gaps), gaps, example))

        scores = {}
        for at in local_targets:
            if row[at] == "?":
                continue
            # Predict each measurement from its peers without using that
            # measurement to select the peers.
            neighbors = sorted(
                (max(0.0, total - gaps[at]), example[at])
                for total, gaps, example in comparisons
                if example[at] != "?"
            )
            if len(neighbors) < 4:
                continue
            cutoff = neighbors[min(8, len(neighbors) - 1)][0]
            values = [value for distance, value in neighbors
                      if distance <= cutoff + 1e-12]
            center = median(values)
            spread = 1.4826 * median(abs(value - center) for value in values)
            scores[at] = abs(row[at] - center) / max(floors[at], spread)
        return scores

    # Use leave-one-out residuals to account for naturally variable
    # measurements and for rare but genuine combinations in the training set.
    reference = {at: [] for at in local_targets}
    for index, row in enumerate(rows):
        for at, score in local_scores(row, index).items():
            reference[at].append(score)

    thresholds = {}
    for at, values in reference.items():
        values.sort()
        upper = values[int(0.98 * (len(values) - 1))] if values else 0.0
        thresholds[at] = max(2.8, upper)

    indices_by_id = {car["car_id"]: index for index, car in enumerate(train)}
    scores = []
    for car in test:
        row = row_for(car)
        score = 2.0 if "?" in row else 0.0
        for at, (low, high) in bounds.items():
            value = row[at]
            if value != "?" and (value < low or value > high):
                excess = max(low - value, value - high)
                score = max(score, 0.5 + excess / (2.0 * floors[at]))

        excluded = indices_by_id.get(car["car_id"])
        for at, residual in local_scores(row, excluded).items():
            score = max(score, residual / thresholds[at])
        scores.append(float(score))

    return {"scores": scores, "flags": [score > 1.0 for score in scores]}
