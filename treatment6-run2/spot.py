from math import isfinite
from statistics import median

import ezr
from guess import guess


_COLUMNS = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
_DISCRETE = ("Clndrs", "Model", "origin")

# Minimum tolerances in the original measurement units.
_RESOLUTION = {
    "Clndrs": 1.0,
    "Volume": 10.0,
    "Model": 1.0,
    "Lbs-": 150.0,
    "Acc+": 1.0,
    "Mpg+": 5.0,
}


def spot(train, test):
    """Score unusual measurements and fuel economy claims in test order."""
    scores = [0.0] * len(test)
    usable = []
    for index, car in enumerate(test):
        if any(
            not isinstance(car.get(name), (int, float))
            or not isfinite(car[name])
            or car[name] <= 0
            for name in _COLUMNS
        ):
            scores[index] = 10.0
        else:
            usable.append(index)

    if train and usable:
        table = ezr.Tbl([
            list(_COLUMNS),
            *([car[name] for name in _COLUMNS] for car in train),
        ])
        known = {name: {car[name] for car in train} for name in _DISCRETE}
        bounds = {}
        for name, resolution in _RESOLUTION.items():
            values = [car[name] for car in train]
            low, high = min(values), max(values)
            bounds[name] = low, high, max(resolution, 0.04 * (high - low))

        predictions = guess(train, [test[index] for index in usable])["mpg"]
        # Compare each measurement with peers selected independently of it.
        contexts = {
            "Volume": ("Clndrs", "Model", "origin", "Lbs-"),
            "Lbs-": ("Clndrs", "Volume", "Model", "origin"),
            "Acc+": ("Clndrs", "Volume", "Model", "origin", "Lbs-"),
            "Mpg+": ("Clndrs", "Volume", "Model", "origin", "Lbs-"),
        }
        peer_columns = {
            name: [table.cols[_COLUMNS.index(key)] for key in keys]
            for name, keys in contexts.items()
        }

        for index, predicted_mpg in zip(usable, predictions):
            car = test[index]
            score = 0.0
            for name, allowed in known.items():
                value = car[name]
                if value not in allowed:
                    if name != "Model" or value != int(value):
                        score = max(score, 4.0)
            for name, (low, high, scale) in bounds.items():
                excess = max(low - car[name], car[name] - high, 0.0)
                score = max(score, excess / scale)

            if len(train) >= 8:
                row = [car[name] for name in _COLUMNS]
                for name, columns in peer_columns.items():
                    position = _COLUMNS.index(name)
                    neighbors = sorted(
                        (
                            sum(
                                ezr.gap(col, row[col.at], peer[col.at]) ** 2
                                for col in columns
                            ),
                            peer[position],
                        )
                        for peer in table.rows
                    )
                    radius = neighbors[min(11, len(neighbors) - 1)][0]
                    values = [value for distance, value in neighbors if distance <= radius]
                    center = median(values)
                    spread = 1.4826 * median(abs(value - center) for value in values)
                    scale = max(_RESOLUTION[name], spread)
                    deviation = abs(car[name] - center)
                    if name == "Mpg+":
                        # Use both the contextual median and the existing MPG
                        # predictor when judging how far a claim departs from peers.
                        deviation = min(deviation, abs(car[name] - predicted_mpg))
                        if car[name] > max(center, predicted_mpg):
                            deviation *= 1.25
                    score = max(score, deviation / scale)

            scores[index] = float(score)

    return {"scores": scores, "flags": [score >= 3.5 for score in scores]}
