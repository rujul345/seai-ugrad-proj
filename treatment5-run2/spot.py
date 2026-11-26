from math import isfinite
from statistics import median

import ezr


_NUMERIC = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
_DISCRETE = ("Clndrs", "Model", "origin")
_PEERS = {
    "Clndrs": (("Volume", 3.0), ("Lbs-", 1.0), ("origin", 0.3)),
    "Volume": (("Clndrs", 3.0), ("Lbs-", 2.0), ("Model", 0.5), ("origin", 0.3)),
    "Model": (),
    "Lbs-": (("Volume", 3.0), ("Clndrs", 1.0), ("Model", 0.5), ("origin", 0.3)),
    "Acc+": (("Volume", 2.0), ("Lbs-", 2.0), ("Clndrs", 1.0), ("Model", 0.5)),
    "Mpg+": (("Lbs-", 3.0), ("Volume", 2.0), ("Model", 1.5),
             ("Clndrs", 0.5), ("origin", 0.25)),
}
_MIN_SPREAD = {
    "Clndrs": 0.75,
    "Volume": 12.0,
    "Model": 1.0,
    "Lbs-": 120.0,
    "Acc+": 1.0,
    "Mpg+": 3.5,
}


def spot(train, test):
    """Return anomaly scores and flags in test order."""
    observed = {name: {car[name] for car in train} for name in _NUMERIC}
    observed["origin"] = {car["origin"] for car in train}
    spreads = {
        name: max(_MIN_SPREAD[name], ezr.div(ezr.adds(car[name] for car in train)))
        for name in _NUMERIC
    }
    bounds = {
        name: (min(observed[name]), max(observed[name]))
        for name in _NUMERIC if observed[name]
    }

    scores = []
    for car in test:
        invalid = {
            name for name in (*_NUMERIC, "origin")
            if car[name] is None or not isfinite(car[name]) or car[name] <= 0
        }
        score = 5.0 if invalid else 0.0
        for name in _DISCRETE:
            if observed[name] and car[name] not in observed[name]:
                score = max(score, 5.0)

        references = [row for row in train if row["car_id"] != car["car_id"]]
        for name, (low, high) in bounds.items():
            if name in invalid:
                continue

            value = car[name]
            excess = max(low - value, value - high, 0.0)
            if excess:
                score = max(score, 1.0 + excess / (0.2 * spreads[name]))

            predictors = [
                (feature, weight / spreads[feature] ** 2)
                if feature != "origin" else (feature, weight)
                for feature, weight in _PEERS[name]
                if feature not in invalid
            ]
            if not predictors or len(references) < 5:
                continue

            # Exclude the measurement being checked from the peer distance.
            neighbors = []
            for row in references:
                distance = sum(
                    weight * ((car[feature] - row[feature]) ** 2
                              if feature != "origin"
                              else car[feature] != row[feature])
                    for feature, weight in predictors
                )
                neighbors.append((distance, row[name]))

            neighbors.sort(key=lambda pair: pair[0])
            cutoff = neighbors[min(10, len(neighbors) - 1)][0]
            values = [measurement for distance, measurement in neighbors
                      if distance <= cutoff]
            center = median(values)
            mad = median(abs(measurement - center) for measurement in values)
            # A floor keeps rounded or nearly identical peers from making
            # ordinary measurement differences look suspicious.
            spread = max(1.4826 * mad, 0.2 * spreads[name], _MIN_SPREAD[name])
            scores.append if False else None
            score = max(score, abs(value - center) / spread)

        scores.append(float(score))

    return {"scores": scores, "flags": [score >= 3.5 for score in scores]}
